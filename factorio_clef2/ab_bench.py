"""Fixed-seed A/B benchmark runner CLI for Factorio 2.1.25 (Clef-2 System1 / Hybrid / Qwen4 Chat / RuleBased).

Runs combinations of `(policy, observation_formatter, memory_harness)` on the same fixed seed
(e.g., `seed=12345` freeplay smelting/automation or `base/supply` scenario) and aggregates
milestones, steps, elapsed game ticks, LLM/System1 latencies, input/output tokens, error rate,
and stuck detections into JSON and Markdown comparison tables.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .env import FactorioEnv, FactorioEnvConfig
from .factorio_recipes import inserter_positions, is_drill_feeding_furnace, is_point_in_entity
from .mock_server import MockSystemOneServer
from .runner import (
    AgentRunner,
    Clef2OpenAIPolicy,
    Clef2PolicyConfig,
    Clef2SystemOnePolicy,
    CompactJsonFormatter,
    DiffAndGridFormatter,
    MemoryHarness,
    ObservationFormatter,
    OpenAIChatPolicy,
    PersistentEntityRegistryMemory,
    Policy,
    RuleBasedPolicy,
    SlidingWindowMemory,
    SummaryScratchpadMemory,
)
from .workspace import AIWorkspaceMemory


TASK_DEFAULT_MAX_STEPS: dict[str, int] = {
    "freeplay_smelt": 25,
    "freeplay_automate": 30,
    "freeplay_drill_strict": 45,
    "freeplay_auto_smelt_chain": 60,
    "freeplay_red_science": 140,
    "freeplay_steam_lab": 160,
    "freeplay_red_science_auto": 220,
    "freeplay_green_science_auto": 280,
    "base_supply": 30,
}

TASK_DEFAULT_STALL_PATIENCE: dict[str, int] = {
    "freeplay_green_science_auto": 30,
}

DEFAULT_STALL_PATIENCE: int = 25


@dataclass(frozen=True)
class BenchmarkTaskSpec:
    name: str
    goal: str
    mode: str  # "freeplay" | "scenario"
    scenario: str
    seed: int
    starting_items: str
    game_speed: float
    max_steps: int
    stop_condition: Callable[[dict[str, Any]], bool]
    stall_patience: int | None = DEFAULT_STALL_PATIENCE


@dataclass(frozen=True)
class ABVariantSpec:
    label: str
    policy_type: str  # "clef2_system1" | "clef2_hybrid" | "openai_chat" | "rule_based"
    formatter_type: str = "compact_json"  # "compact_json" | "diff_and_grid"
    memory_type: str = "summary_scratchpad"  # "sliding_window" | "summary_scratchpad"
    base_url: str = "http://127.0.0.1:8000"
    model: str = "Cloudflare/clef-2"
    systemone_base_url: str | None = None
    systemone_model: str | None = None
    api_key: str = field(default="EMPTY", repr=False)
    confidence_threshold: float = 0.60
    confidence_margin_threshold: float = 0.0
    stuck_threshold: float = 0.70
    enable_need_system2: bool = False
    need_system2_threshold: float = 0.50
    max_candidates: int = 16
    temperature: float = 0.0
    max_tokens: int = 256
    enable_thinking: bool | None = None
    presence_penalty: float | None = None
    reasoning_close_mode: str | None = None
    reserve_answer_tokens: bool | None = None
    answer_reserve_tokens: int | None = None
    post_thinking: dict[str, Any] | None = None
    candidate_constrained: bool = False
    enable_workspace_tools: bool = False
    max_tool_turns: int = 3
    use_ai_coords: bool = False
    timeout: float = 60.0
    policy_factory: Callable[[], Policy] | None = None


_HYBRID_V3_COMMON_PRESET: dict[str, Any] = {
    "policy_type": "clef2_hybrid",
    "formatter_type": "compact_json",
    "memory_type": "ai_workspace",
    "stuck_threshold": 0.70,
    "max_candidates": 24,
    "temperature": 0.0,
    "max_tokens": 2048,
    "enable_thinking": True,
    "presence_penalty": 0.5,
    "reasoning_close_mode": "soft",
    "reserve_answer_tokens": True,
    "answer_reserve_tokens": 256,
    "post_thinking": {"presence_penalty": 0.0, "temperature": 0.0},
    "candidate_constrained": True,
    "enable_workspace_tools": True,
    "max_tool_turns": 3,
    "use_ai_coords": True,
}

VARIANT_PRESETS: dict[str, dict[str, Any]] = {
    "hybrid_v3_think_soft": {
        **_HYBRID_V3_COMMON_PRESET,
        "confidence_threshold": 0.55,
        "confidence_margin_threshold": 0.15,
        "enable_need_system2": False,
        "need_system2_threshold": 0.50,
    },
    "hybrid_v3_no_margin_conf04": {
        **_HYBRID_V3_COMMON_PRESET,
        "confidence_threshold": 0.40,
        "confidence_margin_threshold": 0.0,
        "enable_need_system2": False,
        "need_system2_threshold": 0.50,
    },
    "hybrid_v3_need_system2_only": {
        **_HYBRID_V3_COMMON_PRESET,
        "confidence_threshold": 0.0,
        "confidence_margin_threshold": 0.0,
        "enable_need_system2": True,
        "need_system2_threshold": 0.50,
    },
    "qwen4_workspace_think_soft": {
        "policy_type": "openai_chat",
        "formatter_type": "diff_and_grid",
        "memory_type": "ai_workspace",
        "max_candidates": 24,
        "temperature": 0.0,
        "max_tokens": 2048,
        "enable_thinking": True,
        "presence_penalty": 0.5,
        "reasoning_close_mode": "soft",
        "reserve_answer_tokens": True,
        "answer_reserve_tokens": 256,
        "post_thinking": {"presence_penalty": 0.0, "temperature": 0.0},
        "candidate_constrained": True,
        "enable_workspace_tools": True,
        "max_tool_turns": 3,
        "use_ai_coords": True,
    },
    "clef2_s1_only": {
        "policy_type": "clef2_system1",
        "formatter_type": "compact_json",
        "memory_type": "ai_workspace",
        "max_candidates": 24,
        "use_ai_coords": True,
    },
}

HYBRID_ESCALATION_ABLATION_VARIANTS: tuple[str, ...] = (
    "hybrid_v3_think_soft",
    "hybrid_v3_no_margin_conf04",
    "hybrid_v3_need_system2_only",
)

CAMPAIGN_VARIANT_ALIASES: dict[str, tuple[str, ...]] = {
    "hybrid_escalation_ablation": HYBRID_ESCALATION_ABLATION_VARIANTS,
}


def expand_variant_preset_names(names: Sequence[str]) -> list[str]:
    """Expand preset names and campaign aliases (e.g. `hybrid_escalation_ablation`)."""
    expanded: list[str] = []
    for raw in names:
        token = raw.strip()
        if not token:
            continue
        if token in CAMPAIGN_VARIANT_ALIASES:
            expanded.extend(CAMPAIGN_VARIANT_ALIASES[token])
        elif token in VARIANT_PRESETS:
            expanded.append(token)
        else:
            known = sorted(set(VARIANT_PRESETS.keys()) | set(CAMPAIGN_VARIANT_ALIASES.keys()))
            raise ValueError(f"Unknown variant preset {token!r}. Supported: {known}")
    return expanded


def build_variant_preset(
    preset_name: str,
    *,
    base_url: str = "http://127.0.0.1:8000",
    model: str = "Qwen/Qwen4-35B-A3B",
    systemone_base_url: str | None = None,
    systemone_model: str | None = "Cloudflare/clef-2",
    api_key: str = "EMPTY",
    timeout: float = 60.0,
    max_tokens: int | None = None,
    need_system2_threshold: float | None = None,
    label: str | None = None,
) -> ABVariantSpec:
    """Instantiate a canonical `ABVariantSpec` from `VARIANT_PRESETS`."""
    if preset_name not in VARIANT_PRESETS:
        raise ValueError(
            f"Unknown variant preset {preset_name!r}. Supported: {sorted(VARIANT_PRESETS.keys())}"
        )
    params = dict(VARIANT_PRESETS[preset_name])
    if params.get("post_thinking") is not None:
        params["post_thinking"] = dict(params["post_thinking"])
    if max_tokens is not None:
        params["max_tokens"] = int(max_tokens)
    if need_system2_threshold is not None:
        params["need_system2_threshold"] = float(need_system2_threshold)
    return ABVariantSpec(
        label=label or preset_name,
        base_url=base_url,
        model=model,
        systemone_base_url=systemone_base_url,
        systemone_model=systemone_model,
        api_key=api_key,
        timeout=timeout,
        **params,
    )


def build_hybrid_escalation_ablation_variants(
    *,
    base_url: str = "http://127.0.0.1:8000",
    model: str = "Qwen/Qwen4-35B-A3B",
    systemone_base_url: str | None = None,
    systemone_model: str | None = "Cloudflare/clef-2",
    api_key: str = "EMPTY",
    timeout: float = 60.0,
    max_tokens: int | None = None,
    need_system2_threshold: float | None = None,
) -> list[ABVariantSpec]:
    """Build the 3-variant escalation ablation comparison set."""
    return [
        build_variant_preset(
            name,
            base_url=base_url,
            model=model,
            systemone_base_url=systemone_base_url,
            systemone_model=systemone_model,
            api_key=api_key,
            timeout=timeout,
            max_tokens=max_tokens,
            need_system2_threshold=need_system2_threshold,
        )
        for name in HYBRID_ESCALATION_ABLATION_VARIANTS
    ]


def _entity_has_fuel_or_working(entity: Mapping[str, Any]) -> bool:
    """Return True if a burner entity currently holds fuel, has burning energy, or is working."""
    if str(entity.get("status") or "") == "working":
        return True
    if int(entity.get("fuel_count") or 0) > 0:
        return True
    if float(entity.get("burner_fuel_j") or 0.0) > 0.0:
        return True
    invs = entity.get("inventories") or {}
    fuel_inv = invs.get("fuel") or {}
    return sum(int(v) for v in fuel_inv.values()) > 0


def find_connected_iron_smelt_pairs(state: Mapping[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Return `(drill, furnace)` pairs where a burner-mining-drill on iron-ore feeds directly into a stone-furnace."""
    entities = [e for e in (state.get("nearby_entities") or []) if isinstance(e, Mapping)]
    drills = [dict(e) for e in entities if e.get("name") == "burner-mining-drill"]
    furnaces = [dict(e) for e in entities if e.get("name") == "stone-furnace"]
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for d in drills:
        mt = d.get("mining_target")
        if mt is not None and str(mt) != "iron-ore":
            continue
        for f in furnaces:
            if is_drill_feeding_furnace(d, f):
                pairs.append((d, f))
    return pairs


def is_auto_smelt_chain_complete(state: Mapping[str, Any], *, min_iron_plates: int = 5) -> bool:
    """Strict Tier 3 completion check: connected iron drill->furnace chain, both fueled/working, >=5 iron-plate."""
    pairs = find_connected_iron_smelt_pairs(state)
    if not pairs:
        return False
    active_pairs = [
        (d, f)
        for d, f in pairs
        if _entity_has_fuel_or_working(d) and _entity_has_fuel_or_working(f)
    ]
    if not active_pairs:
        return False

    produced_plates = int(((state.get("production_stats") or {}).get("produced") or {}).get("iron-plate", 0))
    inv_plates = int(((state.get("agent") or {}).get("inventory") or {}).get("iron-plate", 0))
    furnace_out_plates = sum(
        int((((f.get("inventories") or {}).get("output") or {}).get("iron-plate", 0)))
        for _d, f in active_pairs
    )
    return max(produced_plates, inv_plates + furnace_out_plates) >= int(min_iron_plates)


def is_red_science_complete(state: Mapping[str, Any], *, min_packs: int = 2) -> bool:
    """Strict Tier 4 completion check: iron+copper smelted, >=1 fueled burner-mining-drill, >=2 red science."""
    produced = (state.get("production_stats") or {}).get("produced") or {}
    inv = (state.get("agent") or {}).get("inventory") or {}

    packs = max(
        int(produced.get("automation-science-pack", 0)),
        int(inv.get("automation-science-pack", 0)),
    )
    if packs < int(min_packs):
        return False
    has_iron = int(produced.get("iron-plate", 0)) >= 1 or int(inv.get("iron-plate", 0)) >= 1
    has_copper = int(produced.get("copper-plate", 0)) >= 1 or int(inv.get("copper-plate", 0)) >= 1
    if not (has_iron and has_copper):
        return False

    nearby_fueled_drill = any(
        isinstance(e, Mapping)
        and e.get("name") == "burner-mining-drill"
        and _entity_has_fuel_or_working(e)
        for e in (state.get("nearby_entities") or [])
    )
    force_summary = state.get("force_entity_summary") or {}
    force_fueled_drill = int(((force_summary.get("burner-mining-drill") or {}).get("fueled", 0))) >= 1
    return nearby_fueled_drill or force_fueled_drill


def _has_force_entity(state: Mapping[str, Any], name: str, *, require_fueled: bool = False) -> bool:
    nearby = [
        e for e in (state.get("nearby_entities") or [])
        if isinstance(e, Mapping) and e.get("name") == name
    ]
    if require_fueled:
        if any(_entity_has_fuel_or_working(e) for e in nearby):
            return True
        summary_entry = ((state.get("force_entity_summary") or {}).get(name) or {})
        return int(summary_entry.get("fueled", 0)) >= 1 or int(summary_entry.get("working", 0)) >= 1
    if nearby:
        return True
    summary_entry = ((state.get("force_entity_summary") or {}).get(name) or {})
    return int(summary_entry.get("count", 0)) >= 1


def _tech_is_researched(state: Mapping[str, Any], tech_name: str) -> bool:
    for entry in (state.get("tech_tree") or []):
        if isinstance(entry, Mapping) and entry.get("name") == tech_name:
            return bool(entry.get("researched"))
    return False


def is_steam_lab_complete(state: Mapping[str, Any]) -> bool:
    """Strict Tier 5 completion check: steam power chain + powered lab + automation research active/progressing."""
    for ent_name in ("offshore-pump", "steam-engine", "small-electric-pole", "lab"):
        if not _has_force_entity(state, ent_name):
            return False
    if not _has_force_entity(state, "boiler", require_fueled=True):
        return False

    research = state.get("research") or {}
    cur_res = research.get("current")
    res_prog = float(research.get("progress") or 0.0)
    auto_done = _tech_is_researched(state, "automation")

    if not (auto_done or cur_res == "automation"):
        return False

    nearby = [e for e in (state.get("nearby_entities") or []) if isinstance(e, Mapping)]
    engines = [e for e in nearby if e.get("name") == "steam-engine"]
    labs = [e for e in nearby if e.get("name") == "lab"]

    # Verify electrical connection when both engine & lab are visible nearby
    if engines and labs:
        engine_nets = {
            e.get("electric_network_id")
            for e in engines
            if e.get("electric_network_id") is not None
        }
        lab_nets = {
            e.get("electric_network_id")
            for e in labs
            if e.get("electric_network_id") is not None
        }
        if engine_nets and lab_nets and not (engine_nets & lab_nets):
            return False

    lab_working = any(str(e.get("status") or "") == "working" for e in labs) or (
        int(((state.get("force_entity_summary") or {}).get("lab") or {}).get("working", 0)) >= 1
    )
    lab_has_pack = any(
        int((((e.get("inventories") or {}).get("input") or {}).get("automation-science-pack", 0))) >= 1
        for e in labs
    )
    if auto_done or res_prog > 0.0:
        return True
    return bool(lab_working and lab_has_pack)


_INSERTER_ENTITY_NAMES: frozenset[str] = frozenset(
    {"inserter", "burner-inserter", "long-handed-inserter", "fast-inserter", "bulk-inserter"}
)
_POST_AUTOMATION_RED_TECHS: tuple[str, ...] = (
    "logistics",
    "electric-mining-drill",
    "gun-turret",
    "lamp",
    "radar",
    "steel-processing",
    "logistic-science-pack",
    "fast-inserter",
)

# Vanilla Factorio 2.1.25 technologies requiring BOTH automation-science-pack & logistic-science-pack.
_GREEN_SCIENCE_TECHS: frozenset[str] = frozenset(
    {
        "landfill",
        "circuit-network",
        "toolbelt",
        "automation-2",
        "logistics-2",
        "advanced-material-processing",
        "electric-energy-distribution-1",
        "engine",
        "fluid-handling",
        "solar-energy",
        "military-2",
        "physical-projectile-damage-2",
        "weapon-shooting-speed-2",
        "automobilism",
        "railway",
        "oil-processing",
        "plastics",
        "sulfur-processing",
        "battery",
        "solar-energy",
        "flammables",
        "gate",
        "concrete",
        "research-speed-1",
        "research-speed-2",
        "inserter-capacity-bonus-1",
        "mining-productivity-1",
        "steel-axe",
    }
)

_GREEN_INTERMEDIATE_RECIPES: frozenset[str] = frozenset({"inserter", "transport-belt"})
_ASSEMBLER_ENTITY_NAMES: frozenset[str] = frozenset(
    {"assembling-machine-1", "assembling-machine-2", "assembling-machine-3"}
)


def _is_green_science_tech(state: Mapping[str, Any], tech_name: str | None) -> bool:
    """Return True if `tech_name` requires both red & green science packs in Factorio 2.1.25."""
    if not tech_name:
        return False
    for entry in (state.get("tech_tree") or []):
        if isinstance(entry, Mapping) and entry.get("name") == tech_name:
            ru = entry.get("research_unit")
            if isinstance(ru, Mapping):
                ings = ru.get("ingredients")
                if isinstance(ings, Mapping):
                    return (
                        int(ings.get("automation-science-pack", 0)) >= 1
                        and int(ings.get("logistic-science-pack", 0)) >= 1
                    )
    return str(tech_name) in _GREEN_SCIENCE_TECHS


def _inserter_connects_to_entity(
    inserter: Mapping[str, Any],
    target: Mapping[str, Any],
) -> tuple[bool, bool]:
    """Return `(feeds_target, pulls_from_target)` for an inserter relative to `target`."""
    t_un = target.get("unit_number")
    feeds = t_un is not None and inserter.get("drop_target_unit_number") == t_un
    pulls = t_un is not None and inserter.get("pickup_target_unit_number") == t_un
    if feeds or pulls:
        return feeds, pulls

    ipos = inserter.get("position")
    tpos = target.get("position")
    if not isinstance(ipos, Mapping) or not isinstance(tpos, Mapping):
        return False, False
    if "x" not in ipos or "y" not in ipos or "x" not in tpos or "y" not in tpos:
        return False, False

    tname = str(target.get("name") or "assembling-machine-1")
    tx, ty = float(tpos["x"]), float(tpos["y"])

    dp = inserter.get("drop_position")
    pp = inserter.get("pickup_position")
    if isinstance(dp, Mapping) and "x" in dp and "y" in dp:
        feeds = is_point_in_entity(float(dp["x"]), float(dp["y"]), tx, ty, entity_name=tname)
    if isinstance(pp, Mapping) and "x" in pp and "y" in pp:
        pulls = is_point_in_entity(float(pp["x"]), float(pp["y"]), tx, ty, entity_name=tname)
    if feeds or pulls:
        return feeds, pulls

    raw_dir = inserter.get("direction") or inserter.get("direction_id")
    if raw_dir is not None:
        try:
            pts = inserter_positions(
                float(ipos["x"]),
                float(ipos["y"]),
                raw_dir,
                inserter_name=str(inserter.get("name") or "inserter"),
            )
            feeds = is_point_in_entity(pts["drop"][0], pts["drop"][1], tx, ty, entity_name=tname)
            pulls = is_point_in_entity(pts["pickup"][0], pts["pickup"][1], tx, ty, entity_name=tname)
        except ValueError:
            pass
    return feeds, pulls


def is_red_science_auto_complete(state: Mapping[str, Any]) -> bool:
    """Strict Tier 6 completion check: steam power + powered red-science assembler + inserter feed + powered lab research."""
    for ent_name in ("offshore-pump", "steam-engine", "small-electric-pole", "lab", "assembling-machine-1"):
        if not _has_force_entity(state, ent_name):
            return False
    if not _has_force_entity(state, "boiler", require_fueled=True):
        return False
    if not any(_has_force_entity(state, ins_name) for ins_name in _INSERTER_ENTITY_NAMES):
        return False

    nearby = [e for e in (state.get("nearby_entities") or []) if isinstance(e, Mapping)]
    engines = [e for e in nearby if e.get("name") == "steam-engine"]
    labs = [e for e in nearby if e.get("name") == "lab"]
    assemblers = [e for e in nearby if e.get("name") == "assembling-machine-1"]
    inserters = [
        e
        for e in nearby
        if e.get("type") == "inserter" or str(e.get("name") or "") in _INSERTER_ENTITY_NAMES
    ]

    engine_nets = {
        e.get("electric_network_id")
        for e in engines
        if e.get("electric_network_id") is not None
    }

    # Verify powered lab connected to steam-engine network
    if engines and labs:
        lab_nets = {
            e.get("electric_network_id")
            for e in labs
            if e.get("electric_network_id") is not None
        }
        if engine_nets and lab_nets and not (engine_nets & lab_nets):
            return False
    if labs and all(str(e.get("status") or "") == "no_power" for e in labs):
        return False

    # Verify at least one powered assembling-machine-1 configured for automation-science-pack
    red_assemblers = [
        a
        for a in assemblers
        if a.get("recipe") == "automation-science-pack"
        and str(a.get("status") or "") != "no_power"
        and (
            not engine_nets
            or a.get("electric_network_id") is None
            or a.get("electric_network_id") in engine_nets
        )
    ]
    if not red_assemblers:
        return False

    # Verify automated inserter feed connected to a powered red-science assembler
    connected_red_assemblers: list[Mapping[str, Any]] = []
    for asm in red_assemblers:
        asm_connected = False
        for ins in inserters:
            # Electric inserters must be powered on the steam network; burner inserters must be fueled/working
            ins_name = str(ins.get("name") or "")
            if ins_name == "burner-inserter":
                if not _entity_has_fuel_or_working(ins):
                    continue
            else:
                if str(ins.get("status") or "") == "no_power":
                    continue
                if (
                    engine_nets
                    and ins.get("electric_network_id") is not None
                    and ins.get("electric_network_id") not in engine_nets
                ):
                    continue
            feeds_asm, pulls_asm = _inserter_connects_to_entity(ins, asm)
            if feeds_asm or pulls_asm:
                asm_connected = True
                break
        if asm_connected:
            connected_red_assemblers.append(asm)

    if not connected_red_assemblers:
        return False

    # Verify operational evidence on a connected red-science assembler
    asm_operational = False
    for asm in connected_red_assemblers:
        invs = asm.get("inventories") or {}
        asm_in = invs.get("input") or {}
        asm_out = invs.get("output") or {}
        if (
            str(asm.get("status") or "") == "working"
            or int(asm_out.get("automation-science-pack", 0)) >= 1
            or (int(asm_in.get("copper-plate", 0)) >= 1 and int(asm_in.get("iron-gear-wheel", 0)) >= 1)
        ):
            asm_operational = True
            break
        # Also accept when an output inserter directly feeds a working/stocked lab
        for ins in inserters:
            _, pulls_asm = _inserter_connects_to_entity(ins, asm)
            if pulls_asm and any(_inserter_connects_to_entity(ins, lb)[0] for lb in labs):
                if any(
                    str(lb.get("status") or "") == "working"
                    or int((((lb.get("inventories") or {}).get("input") or {}).get("automation-science-pack", 0))) >= 1
                    for lb in labs
                ):
                    asm_operational = True
                    break
        if asm_operational:
            break

    if not asm_operational:
        return False

    # Verify powered lab research progress / completion on a red-science technology
    research = state.get("research") or {}
    cur_res = research.get("current")
    res_prog = float(research.get("progress") or 0.0)
    post_auto_done = any(_tech_is_researched(state, t) for t in _POST_AUTOMATION_RED_TECHS)
    if post_auto_done:
        return True
    if not cur_res:
        return False
    if res_prog > 0.0:
        return True

    lab_working = any(str(e.get("status") or "") == "working" for e in labs) or (
        int(((state.get("force_entity_summary") or {}).get("lab") or {}).get("working", 0)) >= 1
    )
    lab_has_pack = any(
        int((((e.get("inventories") or {}).get("input") or {}).get("automation-science-pack", 0))) >= 1
        for e in labs
    )
    return bool(lab_working and lab_has_pack)


def _inserter_is_powered_or_fueled(
    ins: Mapping[str, Any],
    engine_nets: set[Any],
) -> bool:
    ins_name = str(ins.get("name") or "")
    if ins_name == "burner-inserter":
        return _entity_has_fuel_or_working(ins)
    if str(ins.get("status") or "") == "no_power":
        return False
    if (
        engine_nets
        and ins.get("electric_network_id") is not None
        and ins.get("electric_network_id") not in engine_nets
    ):
        return False
    return True


def is_green_science_auto_complete(state: Mapping[str, Any]) -> bool:
    """Strict Tier 7 completion check (vanilla Factorio 2.1.25):
    - Steam power chain + electric grid active
    - Powered assembler producing `logistic-science-pack` connected via powered/fueled inserter
    - Powered intermediate assembler producing `inserter` or `transport-belt` connected via inserter
    - Powered lab progressing (or having completed) a green-science technology using both red & green packs
    """
    for ent_name in ("offshore-pump", "steam-engine", "small-electric-pole", "lab"):
        if not _has_force_entity(state, ent_name):
            return False
    if not _has_force_entity(state, "boiler", require_fueled=True):
        return False
    if not any(_has_force_entity(state, aname) for aname in _ASSEMBLER_ENTITY_NAMES):
        return False
    if not any(_has_force_entity(state, ins_name) for ins_name in _INSERTER_ENTITY_NAMES):
        return False

    nearby = [e for e in (state.get("nearby_entities") or []) if isinstance(e, Mapping)]
    engines = [e for e in nearby if e.get("name") == "steam-engine"]
    labs = [e for e in nearby if e.get("name") == "lab"]
    assemblers = [
        e
        for e in nearby
        if e.get("type") == "assembling-machine" or str(e.get("name") or "") in _ASSEMBLER_ENTITY_NAMES
    ]
    inserters = [
        e
        for e in nearby
        if e.get("type") == "inserter" or str(e.get("name") or "") in _INSERTER_ENTITY_NAMES
    ]

    engine_nets = {
        e.get("electric_network_id")
        for e in engines
        if e.get("electric_network_id") is not None
    }

    # Verify powered lab connected to steam-engine network
    if engines and labs:
        lab_nets = {
            e.get("electric_network_id")
            for e in labs
            if e.get("electric_network_id") is not None
        }
        if engine_nets and lab_nets and not (engine_nets & lab_nets):
            return False
    if labs and all(str(e.get("status") or "") == "no_power" for e in labs):
        return False

    def _is_powered_asm(a: Mapping[str, Any]) -> bool:
        return str(a.get("status") or "") != "no_power" and (
            not engine_nets
            or a.get("electric_network_id") is None
            or a.get("electric_network_id") in engine_nets
        )

    green_assemblers = [
        a for a in assemblers if a.get("recipe") == "logistic-science-pack" and _is_powered_asm(a)
    ]
    inter_assemblers = [
        a for a in assemblers if str(a.get("recipe") or "") in _GREEN_INTERMEDIATE_RECIPES and _is_powered_asm(a)
    ]
    if not green_assemblers or not inter_assemblers:
        return False

    active_inserters = [ins for ins in inserters if _inserter_is_powered_or_fueled(ins, engine_nets)]

    connected_green = [
        asm
        for asm in green_assemblers
        if any(any(_inserter_connects_to_entity(ins, asm)) for ins in active_inserters)
    ]
    connected_inter = [
        asm
        for asm in inter_assemblers
        if any(any(_inserter_connects_to_entity(ins, asm)) for ins in active_inserters)
    ]
    if not connected_green or not connected_inter:
        return False

    produced = (state.get("production_stats") or {}).get("produced") or {}
    green_operational = int(produced.get("logistic-science-pack", 0)) >= 1
    if not green_operational:
        for asm in connected_green:
            invs = asm.get("inventories") or {}
            asm_in = invs.get("input") or {}
            asm_out = invs.get("output") or {}
            if (
                str(asm.get("status") or "") == "working"
                or int(asm_out.get("logistic-science-pack", 0)) >= 1
                or (int(asm_in.get("inserter", 0)) >= 1 and int(asm_in.get("transport-belt", 0)) >= 1)
            ):
                green_operational = True
                break
            for ins in active_inserters:
                _, pulls_asm = _inserter_connects_to_entity(ins, asm)
                if pulls_asm and any(_inserter_connects_to_entity(ins, lb)[0] for lb in labs):
                    if any(
                        int((((lb.get("inventories") or {}).get("input") or {}).get("logistic-science-pack", 0))) >= 1
                        for lb in labs
                    ):
                        green_operational = True
                        break
            if green_operational:
                break
    if not green_operational:
        return False

    # Verify green-science research completion or active progress with both red & green packs
    green_tech_done = any(
        isinstance(t, Mapping)
        and bool(t.get("researched"))
        and _is_green_science_tech(state, str(t.get("name") or ""))
        for t in (state.get("tech_tree") or [])
    )
    if green_tech_done:
        return True

    research = state.get("research") or {}
    cur_res = research.get("current")
    res_prog = float(research.get("progress") or 0.0)
    if not _is_green_science_tech(state, str(cur_res) if cur_res else None):
        return False
    if res_prog > 0.0:
        return True

    lab_working_both = any(
        str(lb.get("status") or "") == "working"
        and int((((lb.get("inventories") or {}).get("input") or {}).get("automation-science-pack", 0))) >= 1
        and int((((lb.get("inventories") or {}).get("input") or {}).get("logistic-science-pack", 0))) >= 1
        for lb in labs
    )
    return bool(lab_working_both)


def build_task_spec(
    task_name: str,
    *,
    seed: int = 12345,
    max_steps: int | None = None,
    stall_patience: int | None = None,
    game_speed: float = 4.0,
    target_plates: int = 1,
    target_level: int = 2,
) -> BenchmarkTaskSpec:
    """Create a canonical Factorio benchmark task preset."""
    eff_max_steps = int(max_steps) if max_steps is not None else TASK_DEFAULT_MAX_STEPS.get(task_name, 30)
    raw_stall = (
        TASK_DEFAULT_STALL_PATIENCE.get(task_name, DEFAULT_STALL_PATIENCE)
        if stall_patience is None
        else stall_patience
    )
    eff_stall = int(raw_stall) if int(raw_stall) > 0 else None
    if task_name == "freeplay_smelt":
        return BenchmarkTaskSpec(
            name="freeplay_smelt",
            goal="Bootstrap smelting and produce iron-plate, then prepare for automation.",
            mode="freeplay",
            scenario="base/freeplay",
            seed=seed,
            starting_items="none",
            game_speed=game_speed,
            max_steps=eff_max_steps,
            stall_patience=eff_stall,
            stop_condition=lambda s: (
                int((s.get("agent") or {}).get("inventory", {}).get("iron-plate", 0)) >= target_plates
            ),
        )
    if task_name == "freeplay_automate":
        return BenchmarkTaskSpec(
            name="freeplay_automate",
            goal="Bootstrap smelting, produce iron-plate, and build a burner-mining-drill for automation.",
            mode="freeplay",
            scenario="base/freeplay",
            seed=seed,
            starting_items="none",
            game_speed=game_speed,
            max_steps=eff_max_steps,
            stall_patience=eff_stall,
            stop_condition=lambda s: (
                any(
                    e.get("name") == "burner-mining-drill"
                    for e in (s.get("nearby_entities") or [])
                    if isinstance(e, Mapping)
                )
                or int((s.get("production_stats") or {}).get("produced", {}).get("iron-plate", 0))
                >= max(10, target_plates)
            ),
        )
    if task_name == "freeplay_drill_strict":
        return BenchmarkTaskSpec(
            name="freeplay_drill_strict",
            goal=(
                "Bootstrap smelting, produce at least 9 iron-plate and gather 5 stone, "
                "craft a burner-mining-drill (requires 3 iron-gear-wheel, 1 stone-furnace, 3 iron-plate), "
                "and place the burner-mining-drill on an ore patch."
            ),
            mode="freeplay",
            scenario="base/freeplay",
            seed=seed,
            starting_items="none",
            game_speed=game_speed,
            max_steps=eff_max_steps,
            stall_patience=eff_stall,
            stop_condition=lambda s: any(
                e.get("name") == "burner-mining-drill"
                for e in (s.get("nearby_entities") or [])
                if isinstance(e, Mapping)
            ),
        )
    if task_name == "freeplay_auto_smelt_chain":
        min_plates = max(5, int(target_plates)) if target_plates != 1 else 5
        return BenchmarkTaskSpec(
            name="freeplay_auto_smelt_chain",
            goal=(
                "Build a directional auto-smelting chain on iron-ore: "
                "place a burner-mining-drill on the iron-ore patch, place a stone-furnace directly at "
                "the drill's directional output drop tile (so ore drops directly into the furnace), "
                "fuel BOTH the drill and the adjacent stone-furnace, and produce at least "
                f"{min_plates} iron-plate."
            ),
            mode="freeplay",
            scenario="base/freeplay",
            seed=seed,
            starting_items="none",
            game_speed=game_speed,
            max_steps=eff_max_steps,
            stall_patience=eff_stall,
            stop_condition=lambda s, mp=min_plates: is_auto_smelt_chain_complete(s, min_iron_plates=mp),
        )
    if task_name == "freeplay_red_science":
        return BenchmarkTaskSpec(
            name="freeplay_red_science",
            goal=(
                "Manage all 4 starter resources (iron-ore, copper-ore, coal, stone) and follow Factorio 2.1 "
                "non-cheating trigger technologies shown in tech_tree: operate at least 1 fueled burner-mining-drill, "
                "produce >=50 iron-plate (unlocks steam-power) and >=10 copper-plate (unlocks electronics), "
                "craft 1 lab (unlocks automation-science-pack), and craft at least 2 automation-science-pack."
            ),
            mode="freeplay",
            scenario="base/freeplay",
            seed=seed,
            starting_items="none",
            game_speed=game_speed,
            max_steps=eff_max_steps,
            stall_patience=eff_stall,
            stop_condition=lambda s: is_red_science_complete(s, min_packs=2),
        )
    if task_name == "freeplay_steam_lab":
        return BenchmarkTaskSpec(
            name="freeplay_steam_lab",
            goal=(
                "Complete the full Factorio 2.1 early-game steam power + research bootstrap without cheats: "
                "unlock steam-power (50 iron-plate), electronics (10 copper-plate), and automation-science-pack "
                "(craft 1 lab); craft automation-science-pack, offshore-pump, boiler, steam-engine, and "
                "small-electric-pole (needs wood); place offshore-pump on water shoreline, connect fueled boiler -> "
                "steam-engine -> small-electric-pole -> lab, insert automation-science-pack into the lab, "
                "and start researching 'automation' with active research progress."
            ),
            mode="freeplay",
            scenario="base/freeplay",
            seed=seed,
            starting_items="none",
            game_speed=game_speed,
            max_steps=eff_max_steps,
            stall_patience=eff_stall,
            stop_condition=is_steam_lab_complete,
        )
    if task_name == "freeplay_red_science_auto":
        return BenchmarkTaskSpec(
            name="freeplay_red_science_auto",
            goal=(
                "Build a non-cheating Factorio 2.1 automated red-science production line + powered research: "
                "(1) establish steam power (offshore-pump -> fueled boiler -> steam-engine -> small-electric-pole -> lab) "
                "and complete 'automation' research (10 automation-science-pack) to unlock assembling-machine-1; "
                "(2) craft & place a powered assembling-machine-1 with recipe 'automation-science-pack' and automated "
                "inserter feed (e.g. chest -> inserter -> assembling-machine-1 -> inserter -> lab, using "
                "red_science_auto_layout in run_python); "
                "(3) supply ingredients so the assembler operates and feeds the powered lab while a red-science "
                "technology (e.g. logistics or electric-mining-drill) actively progresses."
            ),
            mode="freeplay",
            scenario="base/freeplay",
            seed=seed,
            starting_items="none",
            game_speed=game_speed,
            max_steps=eff_max_steps,
            stall_patience=eff_stall,
            stop_condition=is_red_science_auto_complete,
        )
    if task_name == "freeplay_green_science_auto":
        return BenchmarkTaskSpec(
            name="freeplay_green_science_auto",
            goal=(
                "Build a non-cheating Factorio 2.1.25 automated green-science (`logistic-science-pack`) "
                "production line + red+green lab research: "
                "(1) establish steam power (offshore-pump -> fueled boiler -> steam-engine -> small-electric-pole -> lab), "
                "clear blocking trees/rocks with clear_obstacles if needed, research 'automation' (10 red packs) "
                "and 'logistic-science-pack' (75 red packs, 5s each); "
                "(2) build a powered green-science assembly cell using green_science_auto_layout in run_python: "
                "at least one powered assembling-machine-1 crafting 'logistic-science-pack' AND at least one powered "
                "assembling-machine-1 crafting an intermediate ('transport-belt' or 'inserter') connected via powered "
                "inserters feeding the green assembler and lab; "
                "(3) supply red + green science packs to the powered lab and progress a green-science technology "
                "(immediately available: 'landfill', 'circuit-network', or 'toolbelt'; or 'automation-2' after steel-processing)."
            ),
            mode="freeplay",
            scenario="base/freeplay",
            seed=seed,
            starting_items="none",
            game_speed=game_speed,
            max_steps=eff_max_steps,
            stall_patience=eff_stall,
            stop_condition=is_green_science_auto_complete,
        )
    if task_name == "base_supply":
        if target_level <= 2:
            stop_fn: Callable[[dict[str, Any]], bool] = lambda s: (
                int((s.get("scenario_info") or {}).get("level") or 1) >= 2
                or int(((s.get("scenario_info") or {}).get("delivered") or {}).get("stone", 0)) >= 15
            )
        else:
            stop_fn = lambda s: int((s.get("scenario_info") or {}).get("level") or 1) >= target_level
        return BenchmarkTaskSpec(
            name="base_supply",
            goal="Mine required resources and deliver them into the red delivery chests to complete supply levels.",
            mode="scenario",
            scenario="base/supply",
            seed=seed,
            starting_items="scenario",
            game_speed=game_speed,
            max_steps=eff_max_steps,
            stall_patience=eff_stall,
            stop_condition=stop_fn,
        )
    raise ValueError(f"Unknown task preset: {task_name!r}")


def build_formatter(formatter_type: str) -> ObservationFormatter:
    if formatter_type == "compact_json":
        return CompactJsonFormatter()
    if formatter_type == "diff_and_grid":
        return DiffAndGridFormatter()
    raise ValueError(f"Unsupported formatter_type: {formatter_type!r}")


def build_memory(memory_type: str) -> MemoryHarness:
    if memory_type == "sliding_window":
        return SlidingWindowMemory(window_size=6)
    if memory_type == "summary_scratchpad":
        return SummaryScratchpadMemory(window_size=4)
    if memory_type == "persistent_registry":
        return PersistentEntityRegistryMemory(window_size=4)
    if memory_type == "ai_workspace":
        return AIWorkspaceMemory(window_size=4)
    raise ValueError(f"Unsupported memory_type: {memory_type!r}")


def _build_default_rule_policy(task_name: str) -> RuleBasedPolicy:
    """Simple non-cheating scripted baseline for A/B reference runs."""
    if task_name == "freeplay_green_science_auto":
        return BenchmarkTaskSpec(
            name="freeplay_green_science_auto",
            goal=(
                "Build a non-cheating Factorio 2.1.25 automated green-science (`logistic-science-pack`) "
                "production line + red+green lab research: "
                "(1) establish steam power (offshore-pump -> fueled boiler -> steam-engine -> small-electric-pole -> lab), "
                "clear blocking trees/rocks with clear_obstacles if needed, research 'automation' (10 red packs) "
                "and 'logistic-science-pack' (75 red packs, 5s each); "
                "(2) build a powered green-science assembly cell using green_science_auto_layout in run_python: "
                "at least one powered assembling-machine-1 crafting 'logistic-science-pack' AND at least one powered "
                "assembling-machine-1 crafting an intermediate ('transport-belt' or 'inserter') connected via powered "
                "inserters feeding the green assembler and lab; "
                "(3) supply red + green science packs to the powered lab and progress a green-science technology "
                "(immediately available: 'landfill', 'circuit-network', or 'toolbelt'; or 'automation-2' after steel-processing)."
            ),
            mode="freeplay",
            scenario="base/freeplay",
            seed=seed,
            starting_items="none",
            game_speed=game_speed,
            max_steps=eff_max_steps,
            stall_patience=eff_stall,
            stop_condition=is_green_science_auto_complete,
        )
    if task_name == "base_supply":
        def supply_fn(state: dict[str, Any], _step: int, _hist: list[dict[str, Any]]) -> dict[str, Any] | None:
            sc = state.get("scenario_info") or {}
            inv = (state.get("agent") or {}).get("inventory") or {}
            pos = (state.get("agent") or {}).get("position") or {"x": 0.0, "y": 0.0}
            chests = sc.get("delivery_chests") or []
            if any(c.get("contents") for c in chests):
                return {"cmd": "wait_ticks", "ticks": 60}
            req = int((sc.get("required") or {}).get("stone", 15))
            deliv = int((sc.get("delivered") or {}).get("stone", 0))
            need = max(0, req - deliv)
            if need <= 0:
                return None
            have = int(inv.get("stone", 0))
            if have < min(5, need):
                return {"cmd": "mine_nearest", "resource_name": "stone", "count": min(5, need - have), "max_ticks": 1800}
            nearest = min(
                chests,
                key=lambda c: (c["position"]["x"] - pos["x"]) ** 2 + (c["position"]["y"] - pos["y"]) ** 2,
            )
            dx = nearest["position"]["x"] - pos["x"]
            dy = nearest["position"]["y"] - pos["y"]
            if dx * dx + dy * dy > 81.0:
                return {"cmd": "walk_to", "x": nearest["position"]["x"], "y": nearest["position"]["y"], "radius": 5.0}
            return {
                "cmd": "insert_item",
                "unit_number": nearest["unit_number"],
                "item": "stone",
                "count": min(have, need),
                "inventory_type": "chest",
            }
        return RuleBasedPolicy(fn=supply_fn, name="rule_based:supply")

    def smelt_fn(state: dict[str, Any], _step: int, _hist: list[dict[str, Any]]) -> dict[str, Any] | None:
        inv = (state.get("agent") or {}).get("inventory") or {}
        pos = (state.get("agent") or {}).get("position") or {"x": 0.0, "y": 0.0}
        furnaces = [e for e in (state.get("nearby_entities") or []) if e.get("name") == "stone-furnace"]
        if furnaces:
            f = furnaces[0]
            invs = f.get("inventories") or {}
            un = f["unit_number"]
            if (invs.get("output") or {}).get("iron-plate", 0) > 0:
                return {"cmd": "take_item", "unit_number": un, "item": "iron-plate", "count": 5, "inventory_type": "output"}
            if f.get("status") == "working":
                return {"cmd": "wait_ticks", "ticks": 240}
            if not (invs.get("fuel") or {}) and inv.get("coal", 0) > 0:
                return {"cmd": "insert_item", "unit_number": un, "item": "coal", "count": min(inv["coal"], 5), "inventory_type": "fuel"}
            if not (invs.get("input") or {}) and inv.get("iron-ore", 0) > 0:
                return {"cmd": "insert_item", "unit_number": un, "item": "iron-ore", "count": min(inv["iron-ore"], 5), "inventory_type": "input"}
            return {"cmd": "wait_ticks", "ticks": 60}
        if inv.get("stone", 0) < 5 and inv.get("stone-furnace", 0) < 1:
            return {"cmd": "mine_nearest", "resource_name": "stone", "count": 5 - inv.get("stone", 0), "max_ticks": 1800}
        if inv.get("iron-ore", 0) < 3:
            return {"cmd": "mine_nearest", "resource_name": "iron-ore", "count": 3 - inv.get("iron-ore", 0), "max_ticks": 1800}
        if inv.get("coal", 0) < 2:
            return {"cmd": "mine_nearest", "resource_name": "coal", "count": 2 - inv.get("coal", 0), "max_ticks": 1800}
        if inv.get("stone-furnace", 0) < 1:
            return {"cmd": "craft", "recipe": "stone-furnace", "count": 1, "max_ticks": 600}
        return {
            "cmd": "place_entity",
            "item": "stone-furnace",
            "x": round(pos["x"] + 2.0, 2),
            "y": round(pos["y"], 2),
            "direction": "north",
            "find_non_colliding": True,
            "search_radius": 6,
        }

    return RuleBasedPolicy(fn=smelt_fn, name="rule_based:smelt")


def build_policy(
    variant: ABVariantSpec,
    task: BenchmarkTaskSpec,
    formatter: ObservationFormatter,
) -> Policy:
    if variant.policy_factory is not None:
        return variant.policy_factory()
    if variant.policy_type == "rule_based":
        return _build_default_rule_policy(task.name)

    cfg = Clef2PolicyConfig(
        base_url=variant.base_url,
        model=variant.model,
        api_key=variant.api_key,
        goal=task.goal,
        use_systemone=variant.policy_type in {"clef2_system1", "clef2_hybrid", "clef2_openai"},
        systemone_mode="system1" if variant.policy_type == "clef2_system1" else "hybrid",
        systemone_base_url=variant.systemone_base_url,
        systemone_model=variant.systemone_model,
        confidence_threshold=variant.confidence_threshold,
        confidence_margin_threshold=variant.confidence_margin_threshold,
        stuck_threshold=variant.stuck_threshold,
        enable_need_system2=variant.enable_need_system2,
        need_system2_threshold=variant.need_system2_threshold,
        max_candidates=variant.max_candidates,
        strict_systemone_response=variant.policy_type in {"clef2_system1", "clef2_hybrid"},
        temperature=variant.temperature,
        max_tokens=variant.max_tokens,
        enable_thinking=variant.enable_thinking,
        presence_penalty=variant.presence_penalty,
        reasoning_close_mode=variant.reasoning_close_mode,
        reserve_answer_tokens=variant.reserve_answer_tokens,
        answer_reserve_tokens=variant.answer_reserve_tokens,
        post_thinking=variant.post_thinking,
        candidate_constrained=variant.candidate_constrained,
        enable_workspace_tools=variant.enable_workspace_tools or variant.memory_type == "ai_workspace",
        max_tool_turns=variant.max_tool_turns,
        use_ai_coords=variant.use_ai_coords or variant.memory_type == "ai_workspace",
        timeout=variant.timeout,
    )
    if variant.policy_type == "openai_chat":
        return OpenAIChatPolicy(cfg, formatter=formatter)
    if variant.policy_type in {"clef2_system1", "clef2_hybrid"}:
        return Clef2SystemOnePolicy(cfg, formatter=formatter)
    if variant.policy_type == "clef2_openai":
        return Clef2OpenAIPolicy(cfg, formatter=formatter)
    raise ValueError(f"Unsupported policy_type: {variant.policy_type!r}")


def extract_task_milestones(task_name: str, trajectory: Mapping[str, Any]) -> list[str]:
    """Derive consistent task milestones from trajectory states & production stats."""
    metrics = trajectory.get("metrics") or {}
    produced = (metrics.get("production_stats") or {}).get("produced") or {}
    final_inv = metrics.get("final_inventory") or {}
    final_state = trajectory.get("final_state") or {}
    entities = final_state.get("nearby_entities") or []
    scenario = final_state.get("scenario") or {}
    steps = trajectory.get("steps") or []

    placed_items = {
        (s.get("action") or {}).get("item")
        for s in steps
        if (s.get("action") or {}).get("cmd") == "place_entity"
        and (s.get("action_result") or {}).get("ok") is True
    }
    entity_names = {e.get("name") for e in entities if isinstance(e, Mapping)}

    milestones: list[str] = []
    if task_name == "base_supply":
        if produced.get("stone", 0) > 0 or final_inv.get("stone", 0) > 0:
            milestones.append("mined_stone")
        delivered_stone = int((scenario.get("delivered") or {}).get("stone", 0))
        delivered_iron = int((scenario.get("delivered") or {}).get("iron-plate", 0))
        level = int(scenario.get("level") or 1)
        if delivered_stone > 0 or level >= 2:
            milestones.append("delivered_stone")
        if delivered_stone >= 15 or level >= 2:
            milestones.append("supply_level_1_complete")
        if level >= 2:
            if produced.get("stone-furnace", 0) >= 1 or "stone-furnace" in placed_items or "stone-furnace" in entity_names:
                milestones.append("l2_furnace_ready")
            if produced.get("iron-plate", 0) >= 1 or final_inv.get("iron-plate", 0) >= 1:
                milestones.append("l2_smelted_iron_plate")
            if delivered_iron > 0 or level >= 3:
                milestones.append("l2_delivered_iron_plate")
            if level >= 3:
                milestones.append("supply_level_2_complete")
    else:
        if produced.get("stone", 0) >= 5 or produced.get("stone-furnace", 0) >= 1:
            milestones.append("gathered_stone")
        if produced.get("iron-ore", 0) >= 1:
            milestones.append("gathered_iron_ore")
        if task_name in ("freeplay_red_science", "freeplay_steam_lab", "freeplay_red_science_auto", "freeplay_green_science_auto") and (
            produced.get("copper-ore", 0) >= 1 or final_inv.get("copper-ore", 0) >= 1
        ):
            milestones.append("gathered_copper_ore")
        if produced.get("coal", 0) >= 1:
            milestones.append("gathered_coal")
        if task_name in ("freeplay_steam_lab", "freeplay_red_science_auto", "freeplay_green_science_auto") and (
            produced.get("wood", 0) >= 1 or final_inv.get("wood", 0) >= 1
        ):
            milestones.append("gathered_wood")
        if produced.get("stone-furnace", 0) >= 1 or "stone-furnace" in placed_items:
            milestones.append("crafted_stone_furnace")
        if "stone-furnace" in placed_items or "stone-furnace" in entity_names:
            milestones.append("placed_stone_furnace")
        if produced.get("iron-plate", 0) >= 1 or final_inv.get("iron-plate", 0) >= 1:
            milestones.append("smelted_iron_plate")
        if task_name in ("freeplay_red_science", "freeplay_steam_lab", "freeplay_red_science_auto", "freeplay_green_science_auto") and (
            produced.get("copper-plate", 0) >= 1 or final_inv.get("copper-plate", 0) >= 1
        ):
            milestones.append("smelted_copper_plate")
        if produced.get("burner-mining-drill", 0) >= 1 or "burner-mining-drill" in placed_items:
            milestones.append("crafted_burner_mining_drill")
        if "burner-mining-drill" in placed_items or "burner-mining-drill" in entity_names:
            milestones.append("placed_burner_mining_drill")

        if task_name == "freeplay_auto_smelt_chain":
            # Check final_state and step snapshots for directional alignment & active chain
            candidate_states: list[Mapping[str, Any]] = [final_state]
            for s in steps:
                snap = s.get("snapshot")
                if isinstance(snap, Mapping):
                    candidate_states.append(snap)
            if any(find_connected_iron_smelt_pairs(st) for st in candidate_states):
                milestones.append("drill_furnace_aligned")
            if is_auto_smelt_chain_complete(final_state, min_iron_plates=5) or any(
                is_auto_smelt_chain_complete(st, min_iron_plates=5) for st in candidate_states
            ):
                milestones.append("auto_smelt_chain_active")

        if task_name in ("freeplay_red_science", "freeplay_steam_lab", "freeplay_red_science_auto", "freeplay_green_science_auto"):
            fueled_drill = any(
                isinstance(e, Mapping)
                and e.get("name") == "burner-mining-drill"
                and _entity_has_fuel_or_working(e)
                for e in entities
            ) or any(
                isinstance(e, Mapping)
                and e.get("name") == "burner-mining-drill"
                and _entity_has_fuel_or_working(e)
                for s in steps
                for e in ((s.get("snapshot") or {}).get("nearby_entities") or [])
            )
            if fueled_drill:
                milestones.append("fueled_burner_mining_drill")

            all_snaps: list[Mapping[str, Any]] = [final_state] + [
                s["snapshot"] for s in steps if isinstance(s.get("snapshot"), Mapping)
            ]
            if produced.get("copper-plate", 0) >= 10 or any(
                _tech_is_researched(st, "electronics") for st in all_snaps
            ):
                milestones.append("unlocked_electronics")
            if produced.get("iron-plate", 0) >= 50 or any(
                _tech_is_researched(st, "steam-power") for st in all_snaps
            ):
                milestones.append("unlocked_steam_power")
            if produced.get("lab", 0) >= 1 or final_inv.get("lab", 0) >= 1 or "lab" in placed_items:
                milestones.append("crafted_lab")
            if any(_tech_is_researched(st, "automation-science-pack") for st in all_snaps):
                milestones.append("unlocked_red_science")

            red_packs = max(
                int(produced.get("automation-science-pack", 0)),
                int(final_inv.get("automation-science-pack", 0)),
            )
            if red_packs >= 1:
                milestones.append("crafted_red_science_1")
            if task_name == "freeplay_red_science" and red_packs >= 2:
                milestones.append("crafted_red_science_2")

        if task_name in ("freeplay_steam_lab", "freeplay_red_science_auto", "freeplay_green_science_auto"):
            if "offshore-pump" in placed_items or _has_force_entity(final_state, "offshore-pump"):
                milestones.append("placed_offshore_pump")
            if "boiler" in placed_items or _has_force_entity(final_state, "boiler"):
                milestones.append("placed_boiler")
            if _has_force_entity(final_state, "boiler", require_fueled=True):
                milestones.append("fueled_boiler")
            if "steam-engine" in placed_items or _has_force_entity(final_state, "steam-engine"):
                milestones.append("placed_steam_engine")
            if "small-electric-pole" in placed_items or _has_force_entity(final_state, "small-electric-pole"):
                milestones.append("placed_small_electric_pole")
            if "lab" in placed_items or _has_force_entity(final_state, "lab"):
                milestones.append("placed_lab")
            lab_inserted = any(
                (s.get("action") or {}).get("cmd") == "insert_item"
                and (s.get("action") or {}).get("item") == "automation-science-pack"
                and (s.get("action_result") or {}).get("ok") is True
                for s in steps
            )
            if lab_inserted:
                milestones.append("inserted_science_into_lab")
            final_res = final_state.get("research") or {}
            started_auto = (
                final_res.get("current") == "automation"
                or _tech_is_researched(final_state, "automation")
                or any(
                    (s.get("action") or {}).get("cmd") == "start_research"
                    and (s.get("action") or {}).get("tech_name") == "automation"
                    and (s.get("action_result") or {}).get("ok") is True
                    for s in steps
                )
            )
            if started_auto:
                milestones.append("started_automation_research")
            if float(final_res.get("progress") or 0.0) > 0.0 or _tech_is_researched(final_state, "automation"):
                milestones.append("research_progress_positive")

        if task_name in ("freeplay_red_science_auto", "freeplay_green_science_auto"):
            if _tech_is_researched(final_state, "automation") or any(
                _tech_is_researched(st, "automation") for st in all_snaps
            ):
                milestones.append("researched_automation")
            if (
                produced.get("assembling-machine-1", 0) >= 1
                or final_inv.get("assembling-machine-1", 0) >= 1
                or "assembling-machine-1" in placed_items
            ):
                milestones.append("crafted_assembling_machine_1")
            if "assembling-machine-1" in placed_items or _has_force_entity(final_state, "assembling-machine-1"):
                milestones.append("placed_assembling_machine_1")
            if any(
                (s.get("action") or {}).get("cmd") == "set_recipe"
                and (s.get("action") or {}).get("recipe") == "automation-science-pack"
                and (s.get("action_result") or {}).get("ok") is True
                for s in steps
            ) or any(
                isinstance(e, Mapping)
                and e.get("name") == "assembling-machine-1"
                and e.get("recipe") == "automation-science-pack"
                for e in entities
            ):
                milestones.append("set_assembler_red_science")
            if any(ins in placed_items or _has_force_entity(final_state, ins) for ins in _INSERTER_ENTITY_NAMES):
                milestones.append("placed_inserter")
            if task_name == "freeplay_red_science_auto" and is_red_science_auto_complete(final_state):
                milestones.append("automated_red_science_line_active")

        if task_name == "freeplay_green_science_auto":
            if _tech_is_researched(final_state, "logistic-science-pack") or any(
                _tech_is_researched(st, "logistic-science-pack") for st in all_snaps
            ):
                milestones.append("researched_logistic_science_pack")
            if (
                produced.get("logistic-science-pack", 0) >= 1
                or final_inv.get("logistic-science-pack", 0) >= 1
            ):
                milestones.append("crafted_logistic_science_pack")
            if any(
                (s.get("action") or {}).get("cmd") == "set_recipe"
                and (s.get("action") or {}).get("recipe") == "logistic-science-pack"
                and (s.get("action_result") or {}).get("ok") is True
                for s in steps
            ) or any(
                isinstance(e, Mapping)
                and str(e.get("name") or "") in _ASSEMBLER_ENTITY_NAMES
                and e.get("recipe") == "logistic-science-pack"
                for e in entities
            ):
                milestones.append("set_assembler_green_science")
            if any(
                (s.get("action") or {}).get("cmd") == "set_recipe"
                and str((s.get("action") or {}).get("recipe") or "") in _GREEN_INTERMEDIATE_RECIPES
                and (s.get("action_result") or {}).get("ok") is True
                for s in steps
            ) or any(
                isinstance(e, Mapping)
                and str(e.get("name") or "") in _ASSEMBLER_ENTITY_NAMES
                and str(e.get("recipe") or "") in _GREEN_INTERMEDIATE_RECIPES
                for e in entities
            ):
                milestones.append("set_assembler_green_intermediate")
            if any(
                (s.get("action") or {}).get("cmd") == "insert_item"
                and (s.get("action") or {}).get("item") == "logistic-science-pack"
                and (s.get("action_result") or {}).get("ok") is True
                for s in steps
            ) or any(
                isinstance(e, Mapping)
                and e.get("name") == "lab"
                and int((((e.get("inventories") or {}).get("input") or {}).get("logistic-science-pack", 0))) >= 1
                for e in entities
            ):
                milestones.append("inserted_green_science_into_lab")
            final_res = final_state.get("research") or {}
            cur_r = str(final_res.get("current") or "")
            started_green = _is_green_science_tech(final_state, cur_r) or any(
                (s.get("action") or {}).get("cmd") == "start_research"
                and _is_green_science_tech(final_state, str((s.get("action") or {}).get("tech_name") or ""))
                and (s.get("action_result") or {}).get("ok") is True
                for s in steps
            )
            if started_green:
                milestones.append("started_green_science_research")
            if (
                (_is_green_science_tech(final_state, cur_r) and float(final_res.get("progress") or 0.0) > 0.0)
                or any(
                    isinstance(t, Mapping)
                    and bool(t.get("researched"))
                    and _is_green_science_tech(final_state, str(t.get("name") or ""))
                    for t in (final_state.get("tech_tree") or [])
                )
            ):
                milestones.append("green_research_progress_positive")
            if is_green_science_auto_complete(final_state):
                milestones.append("automated_green_science_line_active")

    return milestones


def summarize_trajectory(
    label: str,
    task_name: str,
    trajectory: Mapping[str, Any],
) -> dict[str, Any]:
    """Extract normalized A/B summary row from a single `AgentRunner` trajectory."""
    hcfg = trajectory.get("harness_config") or {}
    env_cfg = hcfg.get("environment") or {}
    m = trajectory.get("metrics") or {}
    milestones = extract_task_milestones(task_name, trajectory)

    s1_calls = int(m.get("systemone_calls", 0))
    chat_calls = int(m.get("chat_calls", 0))
    s1_lat = float(m.get("systemone_latency_seconds", 0.0))
    chat_lat = float(m.get("chat_latency_seconds", 0.0))

    steps = int(m.get("steps_executed", 0))
    succ = int(m.get("actions_succeeded", 0))
    err_rate = m.get("error_rate")
    if err_rate is None and steps > 0:
        err_rate = round(1.0 - succ / steps, 4)

    escalation_reasons: dict[str, int] = {}
    escalation_reason_breakdown: dict[str, int] = {
        "low_confidence": 0,
        "low_margin": 0,
        "need_system2": 0,
        "stuck_or_looping": 0,
    }
    hybrid_steps: list[bool] = []  # True if escalated to system2_fallback, False if system1 accept
    for st in trajectory.get("steps") or []:
        dm = st.get("decision_meta") or {}
        dsrc = dm.get("decision_source")
        if dsrc in {"system1", "system1_legacy"}:
            hybrid_steps.append(False)
        elif dsrc == "system2_fallback":
            hybrid_steps.append(True)
            reason = str(dm.get("fallback_reason") or "fallback")
            escalation_reasons[reason] = escalation_reasons.get(reason, 0) + 1
            tokens = reason.split("_and_")
            for tok in tokens:
                if tok == "low_confidence":
                    escalation_reason_breakdown["low_confidence"] += 1
                elif tok == "low_margin":
                    escalation_reason_breakdown["low_margin"] += 1
                elif tok == "need_system2":
                    escalation_reason_breakdown["need_system2"] += 1
                elif tok in {"stuck", "stuck_or_looping"}:
                    escalation_reason_breakdown["stuck_or_looping"] += 1

    s1_accepts = int(m.get("system1_accepts", 0))
    s2_fallbacks = int(m.get("system2_fallbacks", 0))
    if s1_accepts == 0 and s2_fallbacks == 0 and hybrid_steps:
        s2_fallbacks = sum(1 for x in hybrid_steps if x)
        s1_accepts = len(hybrid_steps) - s2_fallbacks
    s1_s2_total = s1_accepts + s2_fallbacks
    s1_accept_rate = round(s1_accepts / s1_s2_total, 4) if s1_s2_total > 0 else None
    s2_escalation_rate = round(s2_fallbacks / s1_s2_total, 4) if s1_s2_total > 0 else None

    n_hyb = len(hybrid_steps)
    if n_hyb >= 2:
        mid = n_hyb // 2
        first_slice = hybrid_steps[:mid]
        second_slice = hybrid_steps[mid:]
    elif n_hyb == 1:
        first_slice = hybrid_steps
        second_slice = []
    else:
        first_slice = []
        second_slice = []
    first_s2 = sum(1 for x in first_slice if x)
    second_s2 = sum(1 for x in second_slice if x)
    first_half_rate = round(first_s2 / len(first_slice), 4) if first_slice else None
    second_half_rate = round(second_s2 / len(second_slice), 4) if second_slice else None

    elapsed_ticks = int(m.get("elapsed_game_ticks", 0))
    game_seconds = round(elapsed_ticks / 60.0, 2)
    episode_seconds = float(m.get("episode_seconds", 0.0))
    wall_seconds = round(float(m.get("wall_seconds", episode_seconds)), 4)

    return {
        "label": label,
        "task": task_name,
        "seed": env_cfg.get("seed"),
        "policy": hcfg.get("policy"),
        "formatter": hcfg.get("formatter"),
        "memory": hcfg.get("memory"),
        "termination_reason": trajectory.get("termination_reason"),
        "termination_detail": trajectory.get("termination_detail"),
        "goal_reached": trajectory.get("termination_reason") in {"stop_condition_met", "game_finished"},
        "milestones": milestones,
        "milestone_count": len(milestones),
        "steps_executed": steps,
        "elapsed_game_ticks": elapsed_ticks,
        "game_seconds": game_seconds,
        "episode_seconds": episode_seconds,
        "wall_seconds": wall_seconds,
        "mean_decision_ms": m.get("mean_decision_ms"),
        "mean_systemone_ms": round(1000.0 * s1_lat / s1_calls, 3) if s1_calls > 0 else None,
        "mean_chat_ms": round(1000.0 * chat_lat / chat_calls, 3) if chat_calls > 0 else None,
        "systemone_calls": s1_calls,
        "chat_calls": chat_calls,
        "system1_accepts": s1_accepts,
        "system2_fallbacks": s2_fallbacks,
        "s1_accept_rate": s1_accept_rate,
        "s2_escalation_rate": s2_escalation_rate,
        "s2_escalation_first_half_rate": first_half_rate,
        "s2_escalation_second_half_rate": second_half_rate,
        "s2_escalation_halves": {
            "first_half": {
                "steps": len(first_slice),
                "s1_accepts": len(first_slice) - first_s2,
                "s2_fallbacks": first_s2,
                "s2_rate": first_half_rate,
            },
            "second_half": {
                "steps": len(second_slice),
                "s1_accepts": len(second_slice) - second_s2,
                "s2_fallbacks": second_s2,
                "s2_rate": second_half_rate,
            },
        },
        "escalation_reasons": escalation_reasons,
        "escalation_reason_breakdown": escalation_reason_breakdown,
        "input_tokens": int(m.get("total_input_tokens", 0)),
        "output_tokens": int(m.get("total_output_tokens", 0)),
        "systemone_input_tokens": int(m.get("systemone_input_tokens", 0)),
        "systemone_output_tokens": int(m.get("systemone_output_tokens", 0)),
        "chat_input_tokens": int(m.get("chat_input_tokens", 0)),
        "chat_output_tokens": int(m.get("chat_output_tokens", 0)),
        "action_success_rate": m.get("action_success_rate"),
        "error_rate": err_rate,
        "invalid_outputs": int(m.get("invalid_outputs", 0)),
        "stuck_detections": int(m.get("stuck_detections", 0)),
    }


def _fmt_pct(val: Any) -> str:
    if isinstance(val, (int, float)):
        return f"{val * 100:.1f}%"
    return "-"


def _fmt_escalation_cell(row: Mapping[str, Any]) -> str:
    overall = row.get("s2_escalation_rate")
    if not isinstance(overall, (int, float)):
        return "-"
    h1 = row.get("s2_escalation_first_half_rate")
    h2 = row.get("s2_escalation_second_half_rate")
    if isinstance(h1, (int, float)) and isinstance(h2, (int, float)):
        return f"{_fmt_pct(overall)} ({_fmt_pct(h1)}->{_fmt_pct(h2)})"
    if isinstance(h1, (int, float)):
        return f"{_fmt_pct(overall)} ({_fmt_pct(h1)}->-)"
    return _fmt_pct(overall)


def _fmt_breakdown_cell(row: Mapping[str, Any]) -> str:
    bd = row.get("escalation_reason_breakdown")
    if not isinstance(bd, Mapping):
        return "0/0/0/0"
    return (
        f"{int(bd.get('low_confidence', 0))}/"
        f"{int(bd.get('low_margin', 0))}/"
        f"{int(bd.get('need_system2', 0))}/"
        f"{int(bd.get('stuck_or_looping', 0))}"
    )


def summarize_campaign(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-run summary rows by variant label across tasks/seeds."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        lbl = str(r.get("label", "-"))
        grouped.setdefault(lbl, []).append(r)

    out: list[dict[str, Any]] = []
    for lbl, group in grouped.items():
        runs = len(group)
        goals = sum(1 for r in group if r.get("goal_reached"))
        steps_list = [int(r.get("steps_executed", 0)) for r in group]
        ticks_list = [int(r.get("elapsed_game_ticks", 0)) for r in group]
        game_sec_list = [
            float(r.get("game_seconds", round(int(r.get("elapsed_game_ticks", 0)) / 60.0, 2)))
            for r in group
        ]
        wall_sec_list = [
            float(r.get("wall_seconds", r.get("episode_seconds", 0.0))) for r in group
        ]
        ms_list = [int(r.get("milestone_count", len(r.get("milestones") or []))) for r in group]
        err_list = [float(r["error_rate"]) for r in group if isinstance(r.get("error_rate"), (int, float))]

        tot_s1_calls = sum(int(r.get("systemone_calls", 0)) for r in group)
        tot_chat_calls = sum(int(r.get("chat_calls", 0)) for r in group)
        tot_s1_acc = sum(int(r.get("system1_accepts", 0)) for r in group)
        tot_s2_fb = sum(int(r.get("system2_fallbacks", 0)) for r in group)
        tot_hyb = tot_s1_acc + tot_s2_fb

        h1_steps = 0
        h1_s2 = 0
        h2_steps = 0
        h2_s2 = 0
        bd_tot = {
            "low_confidence": 0,
            "low_margin": 0,
            "need_system2": 0,
            "stuck_or_looping": 0,
        }
        for r in group:
            halves = r.get("s2_escalation_halves") or {}
            fh = halves.get("first_half") or {}
            sh = halves.get("second_half") or {}
            h1_steps += int(fh.get("steps", 0))
            h1_s2 += int(fh.get("s2_fallbacks", 0))
            h2_steps += int(sh.get("steps", 0))
            h2_s2 += int(sh.get("s2_fallbacks", 0))
            bd = r.get("escalation_reason_breakdown") or {}
            for k in bd_tot:
                bd_tot[k] += int(bd.get(k, 0))

        tot_in = sum(int(r.get("input_tokens", 0)) for r in group)
        tot_out = sum(int(r.get("output_tokens", 0)) for r in group)
        tot_stuck = sum(int(r.get("stuck_detections", 0)) for r in group)

        out.append(
            {
                "label": lbl,
                "runs": runs,
                "goals_reached": goals,
                "goal_rate": round(goals / runs, 4) if runs > 0 else 0.0,
                "mean_milestone_count": round(sum(ms_list) / runs, 2) if runs > 0 else 0.0,
                "mean_steps": round(sum(steps_list) / runs, 2) if runs > 0 else 0.0,
                "mean_elapsed_game_ticks": round(sum(ticks_list) / runs, 1) if runs > 0 else 0.0,
                "mean_game_seconds": round(sum(game_sec_list) / runs, 2) if runs > 0 else 0.0,
                "mean_wall_seconds": round(sum(wall_sec_list) / runs, 2) if runs > 0 else 0.0,
                "mean_error_rate": round(sum(err_list) / len(err_list), 4) if err_list else None,
                "total_systemone_calls": tot_s1_calls,
                "total_chat_calls": tot_chat_calls,
                "total_system1_accepts": tot_s1_acc,
                "total_system2_fallbacks": tot_s2_fb,
                "s1_accept_rate": round(tot_s1_acc / tot_hyb, 4) if tot_hyb > 0 else None,
                "s2_escalation_rate": round(tot_s2_fb / tot_hyb, 4) if tot_hyb > 0 else None,
                "s2_escalation_first_half_rate": round(h1_s2 / h1_steps, 4) if h1_steps > 0 else None,
                "s2_escalation_second_half_rate": round(h2_s2 / h2_steps, 4) if h2_steps > 0 else None,
                "escalation_reason_breakdown": bd_tot,
                "total_input_tokens": tot_in,
                "total_output_tokens": tot_out,
                "mean_output_tokens": round(tot_out / runs, 1) if runs > 0 else 0.0,
                "total_stuck_detections": tot_stuck,
            }
        )
    return out


def format_campaign_summary_markdown(variant_rows: Sequence[Mapping[str, Any]]) -> str:
    """Render aggregated per-variant escalation & efficiency comparison table."""
    headers = [
        "Variant",
        "Goal",
        "Mean Milestones",
        "Mean Steps",
        "Mean Ticks (Game s)",
        "Mean Wall (s)",
        "S2 Esc (1st->2nd)",
        "Esc Breakdown (conf/marg/ns2/stuck)",
        "Output Tokens (Mean / Total)",
        "Mean Error Rate",
    ]
    align = ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(align) + "|",
    ]
    for r in variant_rows:
        goals_str = f"{r.get('goals_reached', 0)}/{r.get('runs', 0)} ({_fmt_pct(r.get('goal_rate'))})"
        ticks_str = f"{r.get('mean_elapsed_game_ticks', 0)} ({r.get('mean_game_seconds', 0)}s)"
        wall_str = f"{r.get('mean_wall_seconds', 0)}s"
        out_tok_str = f"{r.get('mean_output_tokens', 0)} / {r.get('total_output_tokens', 0)}"
        cells = [
            str(r.get("label", "-")),
            goals_str,
            str(r.get("mean_milestone_count", 0)),
            str(r.get("mean_steps", 0)),
            ticks_str,
            wall_str,
            _fmt_escalation_cell(r),
            _fmt_breakdown_cell(r),
            out_tok_str,
            _fmt_pct(r.get("mean_error_rate")),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _fmt_opt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:.2f}{suffix}"
    return f"{val}{suffix}"


def format_markdown_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render A/B benchmark summary rows as a GitHub-Flavored Markdown comparison table."""
    distinct_tasks = {r.get("task") for r in rows if r.get("task") is not None}
    distinct_seeds = {r.get("seed") for r in rows if r.get("seed") is not None}
    include_task_seed = len(distinct_tasks) > 1 or len(distinct_seeds) > 1

    headers: list[str] = []
    if include_task_seed:
        headers.extend(["Task", "Seed"])
    headers.extend(
        [
            "Variant",
            "Formatter / Memory",
            "Goal",
            "Milestones",
            "Steps",
            "Ticks (Game s)",
            "Wall (s)",
            "S1 / S2 Calls",
            "S2 Esc (1st->2nd)",
            "Esc Breakdown (conf/marg/ns2/stuck)",
            "Mean Lat (S1 / Chat)",
            "Tokens (In / Out)",
            "Error Rate",
            "Stuck",
        ]
    )
    align = (["---", "---:"] if include_task_seed else []) + [
        "---",
        "---",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
        "---:",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(align) + "|",
    ]
    for r in rows:
        goal_str = "PASS" if r.get("goal_reached") else str(r.get("termination_reason", "-"))
        ms_list = r.get("milestones") or []
        ms_str = f"{r.get('milestone_count', len(ms_list))} ({', '.join(ms_list)})" if ms_list else "0"
        ticks_val = int(r.get("elapsed_game_ticks", 0))
        game_sec = r.get("game_seconds")
        if not isinstance(game_sec, (int, float)):
            game_sec = round(ticks_val / 60.0, 2)
        ticks_str = f"{ticks_val} ({game_sec:.1f}s)"
        wall_val = r.get("wall_seconds", r.get("episode_seconds", 0.0))
        wall_str = f"{float(wall_val):.1f}s" if isinstance(wall_val, (int, float)) else "-"
        calls_str = f"{r.get('systemone_calls', 0)} / {r.get('chat_calls', 0)}"
        esc_str = _fmt_escalation_cell(r)
        bd_str = _fmt_breakdown_cell(r)
        lat_str = f"{_fmt_opt(r.get('mean_systemone_ms'), 'ms')} / {_fmt_opt(r.get('mean_chat_ms'), 'ms')}"
        tok_str = f"{r.get('input_tokens', 0)} / {r.get('output_tokens', 0)}"
        err_val = r.get("error_rate")
        err_str = f"{err_val * 100:.1f}%" if isinstance(err_val, (int, float)) else "-"
        fmt_mem = f"{r.get('formatter', '-')} / {r.get('memory', '-')}"
        cells: list[str] = []
        if include_task_seed:
            cells.extend([str(r.get("task", "-")), str(r.get("seed", "-"))])
        cells.extend(
            [
                str(r.get("label", "-")),
                fmt_mem,
                goal_str,
                ms_str,
                str(r.get("steps_executed", 0)),
                ticks_str,
                wall_str,
                calls_str,
                esc_str,
                bd_str,
                lat_str,
                tok_str,
                err_str,
                str(r.get("stuck_detections", 0)),
            ]
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _safe_filename_stem(task: BenchmarkTaskSpec, variant: ABVariantSpec) -> str:
    safe_label = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in variant.label)
    return f"{task.name}_seed{task.seed}_{safe_label}"


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _execute_single_run(
    task: BenchmarkTaskSpec,
    variant: ABVariantSpec,
    *,
    save_trajectories_dir: Path | None,
    render_replays_dir: Path | None,
    render_mp4: bool,
    io_lock: threading.Lock,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str] | None]:
    formatter = build_formatter(variant.formatter_type)
    memory = build_memory(variant.memory_type)
    policy = build_policy(variant, task, formatter)
    env_cfg = FactorioEnvConfig(
        mode=task.mode,
        scenario=task.scenario,
        seed=task.seed,
        starting_items=task.starting_items,
        enable_recycler=False,
        pause_when_idle=True,
        game_speed=task.game_speed,
    )
    stem = _safe_filename_stem(task, variant)
    save_path: Path | None = (save_trajectories_dir / f"{stem}.json") if save_trajectories_dir is not None else None

    with FactorioEnv(env_cfg) as env:
        runner = AgentRunner(
            env,
            policy,
            formatter=formatter,
            memory=memory,
            goal=task.goal,
            max_steps=task.max_steps,
            stall_patience=task.stall_patience,
            stop_condition=task.stop_condition,
        )
        traj = runner.run(reset=True, save_trajectory_path=None)

    if save_path is not None:
        payload_text = json.dumps(traj, indent=2, ensure_ascii=False)
        with io_lock:
            _write_text_atomic(save_path, payload_text)

    replay_info: dict[str, str] | None = None
    if render_replays_dir is not None:
        from .replay_renderer import render_replay_html, render_replay_mp4

        html_path = render_replays_dir / f"{stem}.html"
        title = f"Factorio 2.1.25 — {task.name} (seed={task.seed}, {variant.label})"
        with io_lock:
            render_replays_dir.mkdir(parents=True, exist_ok=True)
        render_replay_html(traj, html_path, title=title)
        replay_info = {"html": str(html_path)}
        if render_mp4:
            mp4_path = render_replays_dir / f"{stem}.mp4"
            render_replay_mp4(traj, mp4_path)
            replay_info["mp4"] = str(mp4_path)

    row = summarize_trajectory(variant.label, task.name, traj)
    if save_path is not None:
        row["trajectory_path"] = str(save_path)
    if replay_info is not None:
        row["replay_html_path"] = replay_info["html"]
        if "mp4" in replay_info:
            row["replay_mp4_path"] = replay_info["mp4"]
    return row, traj, replay_info


def run_parallel_benchmark(
    jobs: Sequence[tuple[BenchmarkTaskSpec, ABVariantSpec]],
    *,
    parallel: int = 1,
    save_trajectories_dir: str | Path | None = None,
    render_replays_dir: str | Path | None = None,
    render_mp4: bool = False,
    out_json: str | Path | None = None,
    out_md: str | Path | None = None,
) -> dict[str, Any]:
    """Execute `(task, variant)` runs sequentially or concurrently via `ThreadPoolExecutor`.

    Each worker instantiates an isolated `FactorioEnv` (unique temp directory + `fcntl`/thread
    serialized dynamic UDP & RCON ports) and shares the configured LLM server for continuous batching.
    """
    if int(parallel) < 1:
        raise ValueError("parallel must be >= 1")
    eff_parallel = int(parallel)
    traj_dir = Path(save_trajectories_dir) if save_trajectories_dir is not None else None
    replay_dir = Path(render_replays_dir) if render_replays_dir is not None else None
    if traj_dir is not None:
        traj_dir.mkdir(parents=True, exist_ok=True)
    if replay_dir is not None:
        replay_dir.mkdir(parents=True, exist_ok=True)

    io_lock = threading.Lock()
    t0 = time.monotonic()
    ordered_rows: list[dict[str, Any] | None] = [None] * len(jobs)
    replays: dict[str, dict[str, str]] = {}

    if eff_parallel == 1 or len(jobs) <= 1:
        for idx, (task, variant) in enumerate(jobs):
            row, _traj, replay_info = _execute_single_run(
                task,
                variant,
                save_trajectories_dir=traj_dir,
                render_replays_dir=replay_dir,
                render_mp4=render_mp4,
                io_lock=io_lock,
            )
            ordered_rows[idx] = row
            if replay_info is not None:
                replays[_safe_filename_stem(task, variant)] = replay_info
    else:
        max_workers = min(eff_parallel, len(jobs))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    _execute_single_run,
                    task,
                    variant,
                    save_trajectories_dir=traj_dir,
                    render_replays_dir=replay_dir,
                    render_mp4=render_mp4,
                    io_lock=io_lock,
                ): (idx, task, variant)
                for idx, (task, variant) in enumerate(jobs)
            }
            for fut in as_completed(future_map):
                idx, task, variant = future_map[fut]
                row, _traj, replay_info = fut.result()
                ordered_rows[idx] = row
                if replay_info is not None:
                    replays[_safe_filename_stem(task, variant)] = replay_info

    wall_seconds = round(time.monotonic() - t0, 3)
    rows = [r for r in ordered_rows if r is not None]
    md_table = format_markdown_table(rows)
    variant_summary = summarize_campaign(rows)
    variant_summary_md = format_campaign_summary_markdown(variant_summary) if variant_summary else ""

    unique_tasks = list(
        {
            (t.name, t.seed, t.max_steps, t.stall_patience, t.game_speed): t
            for t, _v in jobs
        }.values()
    )
    primary_task = unique_tasks[0] if unique_tasks else None
    report: dict[str, Any] = {
        "parallel_workers": eff_parallel,
        "wall_seconds": wall_seconds,
        "tasks": [
            {
                "name": t.name,
                "mode": t.mode,
                "scenario": t.scenario,
                "seed": t.seed,
                "goal": t.goal,
                "max_steps": t.max_steps,
                "stall_patience": t.stall_patience,
                "game_speed": t.game_speed,
            }
            for t in unique_tasks
        ],
        "results": rows,
        "variant_summary": variant_summary,
        "markdown_table": md_table,
        "variant_summary_markdown": variant_summary_md,
    }
    if primary_task is not None and len(unique_tasks) == 1:
        report["task"] = report["tasks"][0]
    if replays:
        report["replays"] = replays

    if out_json is not None:
        _write_text_atomic(Path(out_json), json.dumps(report, indent=2, ensure_ascii=False))

    if out_md is not None:
        if primary_task is not None and len(unique_tasks) == 1:
            header = (
                f"# Factorio 2.1.25 A/B Comparison (`{primary_task.name}`, `seed={primary_task.seed}`)\n\n"
                f"- **Goal**: {primary_task.goal}\n"
                f"- **Max Steps**: {primary_task.max_steps}, **Game Speed**: {primary_task.game_speed}x, "
                f"**Parallel Workers**: {eff_parallel}, **Wall Seconds**: {wall_seconds}s\n\n"
            )
        else:
            task_summary = ", ".join(f"{t.name}(seed={t.seed})" for t in unique_tasks)
            header = (
                f"# Factorio 2.1.25 Parallel Benchmark Matrix\n\n"
                f"- **Tasks**: {task_summary}\n"
                f"- **Parallel Workers**: {eff_parallel}, **Wall Seconds**: {wall_seconds}s\n\n"
            )
        md_body = header + md_table + "\n"
        if variant_summary_md:
            md_body += "\n## Variant Escalation & Efficiency Summary\n\n" + variant_summary_md + "\n"
        _write_text_atomic(Path(out_md), md_body)

    return report


def run_ab_benchmark(
    task: BenchmarkTaskSpec,
    variants: Sequence[ABVariantSpec],
    *,
    parallel: int = 1,
    save_trajectories_dir: str | Path | None = None,
    render_replays_dir: str | Path | None = None,
    render_mp4: bool = False,
    out_json: str | Path | None = None,
    out_md: str | Path | None = None,
) -> dict[str, Any]:
    """Execute all variants on the same fixed seed & task spec and return aggregated report."""
    jobs = [(task, variant) for variant in variants]
    report = run_parallel_benchmark(
        jobs,
        parallel=parallel,
        save_trajectories_dir=save_trajectories_dir,
        render_replays_dir=render_replays_dir,
        render_mp4=render_mp4,
        out_json=out_json,
        out_md=out_md,
    )
    report.setdefault(
        "task",
        {
            "name": task.name,
            "mode": task.mode,
            "scenario": task.scenario,
            "seed": task.seed,
            "goal": task.goal,
            "max_steps": task.max_steps,
            "stall_patience": task.stall_patience,
            "game_speed": task.game_speed,
        },
    )
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fixed-seed Factorio 2.1.25 A/B benchmark CLI for Clef-2 /v1/systemone & OpenAI chat policies."
    )
    parser.add_argument(
        "--task",
        choices=(
            "freeplay_smelt",
            "freeplay_automate",
            "freeplay_drill_strict",
            "freeplay_auto_smelt_chain",
            "freeplay_red_science",
            "freeplay_steam_lab",
            "freeplay_red_science_auto",
            "freeplay_green_science_auto",
            "base_supply",
        ),
        default="freeplay_smelt",
        help="Benchmark task preset.",
    )
    parser.add_argument(
        "--tasks",
        default=None,
        help="Optional comma-separated list of task presets to run in a matrix (overrides --task).",
    )
    parser.add_argument("--seed", type=int, default=12345, help="Fixed map generation seed.")
    parser.add_argument(
        "--seeds",
        default=None,
        help="Optional comma-separated list of map seeds to run in a matrix (overrides --seed).",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of concurrent episode workers via ThreadPoolExecutor (default: 1).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum agent steps per episode (defaults per task preset: Tier 4=140, Tier 5=160, Tier 6=220, Tier 7=280).",
    )
    parser.add_argument(
        "--stall-patience",
        type=int,
        default=None,
        help="Early-stop with termination_reason='stalled' after N consecutive zero-progress steps (default 25, Tier 7=30; 0 disables).",
    )
    parser.add_argument("--game-speed", type=float, default=4.0, help="Headless Factorio game_speed.")
    parser.add_argument("--target-plates", type=int, default=1, help="Target iron-plate count for freeplay_smelt.")
    parser.add_argument("--target-level", type=int, default=2, help="Target supply level for base_supply (2=L1 complete, 3=L2 complete).")
    parser.add_argument(
        "--variants",
        default=None,
        help=(
            "Optional comma-separated named variant presets or campaign alias "
            "(e.g. 'hybrid_v3_think_soft,hybrid_v3_no_margin_conf04,hybrid_v3_need_system2_only' "
            "or 'hybrid_escalation_ablation'). Overrides --policies/--formatters/--memories."
        ),
    )
    parser.add_argument(
        "--policies",
        default="clef2_system1,clef2_hybrid,openai_chat",
        help="Comma-separated policy types (clef2_system1,clef2_hybrid,openai_chat,rule_based).",
    )
    parser.add_argument(
        "--formatters",
        default="compact_json",
        help="Comma-separated ObservationFormatter types (compact_json,diff_and_grid).",
    )
    parser.add_argument(
        "--memories",
        default="summary_scratchpad",
        help="Comma-separated MemoryHarness types (sliding_window,summary_scratchpad,persistent_registry,ai_workspace).",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("SHELF_OPENAI_URL", "http://127.0.0.1:8000"),
        help="System2 / OpenAI chat server URL (defaults to $SHELF_OPENAI_URL or http://127.0.0.1:8000).",
    )
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B", help="Chat model name.")
    parser.add_argument(
        "--systemone-base-url",
        default=os.environ.get("SHELF_SYSTEMONE_URL"),
        help="Optional separate Clef-2 /v1/systemone URL (defaults to $SHELF_SYSTEMONE_URL).",
    )
    parser.add_argument("--systemone-model", default="Cloudflare/clef-2", help="SystemOne model name.")
    parser.add_argument("--api-key", default="EMPTY", help="Bearer API key.")
    parser.add_argument("--confidence-threshold", type=float, default=0.60, help="Hybrid confidence gate threshold.")
    parser.add_argument(
        "--confidence-margin-threshold",
        type=float,
        default=0.0,
        help="Hybrid Top1-Top2 probability margin threshold.",
    )
    parser.add_argument("--stuck-threshold", type=float, default=0.70, help="Hybrid stuck_or_looping noul threshold.")
    parser.add_argument(
        "--enable-need-system2",
        action="store_true",
        help="Add explicit `need_system2` (noul) question to /v1/systemone for Clef-2 self-escalation.",
    )
    parser.add_argument(
        "--need-system2-threshold",
        type=float,
        default=None,
        help="Threshold in [0.0, 1.0] for `need_system2` noul escalation (default: 0.50).",
    )
    parser.add_argument("--max-candidates", type=int, default=16, help="CandidateActionGenerator max candidates.")
    parser.add_argument("--max-tokens", type=int, default=None, help="Max completion tokens for chat policy (default: 256, or preset default when --variants is used).")
    parser.add_argument(
        "--enable-thinking",
        choices=("auto", "true", "false"),
        default="auto",
        help="Chat template thinking mode (auto=server default, true/false=explicit chat_template_kwargs).",
    )
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=None,
        help="OpenAI/shelf presence_penalty in [-2.0, 2.0] (preferred over hard reasoning_budget_tokens).",
    )
    parser.add_argument(
        "--reasoning-close-mode",
        choices=("soft", "hard"),
        default=None,
        help="shelf reasoning_close_mode ('soft' recommended).",
    )
    parser.add_argument(
        "--reserve-answer-tokens",
        action="store_true",
        default=None,
        help="Enable shelf reserve_answer_tokens=true for soft-close answer preservation without hard reasoning budget.",
    )
    parser.add_argument(
        "--answer-reserve-tokens",
        type=int,
        default=None,
        help="Optional shelf answer_reserve_tokens count when reserving answer tokens.",
    )
    parser.add_argument(
        "--post-thinking-json",
        default=None,
        help="Optional JSON object for shelf post_thinking sampling overrides (e.g. '{\"presence_penalty\":0.0,\"temperature\":0.0}').",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP request timeout (seconds) for LLM / SystemOne calls.",
    )
    parser.add_argument(
        "--max-tool-turns",
        type=int,
        default=3,
        help="Maximum System 2 AIWorkspace tool turns per step.",
    )
    parser.add_argument(
        "--use-ai-coords",
        action="store_true",
        help="Generate distant walk_to candidates from AI-authored coords.json entries.",
    )
    parser.add_argument(
        "--candidate-constrained",
        action="store_true",
        help="Constrain chat/System2 policies to select indexed legal candidates [0..K-1] + plan_note.",
    )
    parser.add_argument(
        "--mock-server",
        action="store_true",
        help="Start an in-process local CPU mock /v1/systemone + /v1/chat/completions server.",
    )
    parser.add_argument(
        "--campaign-dir",
        default=None,
        help="Optional campaign output directory (auto-sets campaign_summary.json, campaign_summary.md, and trajectories dir unless explicitly overridden).",
    )
    parser.add_argument("--out-json", default=None, help="Output path for JSON benchmark report.")
    parser.add_argument("--out-md", default=None, help="Output path for Markdown comparison table.")
    parser.add_argument("--save-trajectories-dir", default=None, help="Directory to save per-variant trajectories.")
    parser.add_argument(
        "--render-replays-dir",
        default=None,
        help="Optional directory to render thread-safe 2D HTML5 replays for each completed episode.",
    )
    parser.add_argument(
        "--render-mp4",
        action="store_true",
        help="Also render H.264 MP4 replays alongside HTML5 replays when --render-replays-dir is set.",
    )
    ns = parser.parse_args(argv)
    if ns.parallel < 1:
        parser.error("--parallel must be >= 1")
    ns._max_steps_explicit = ns.max_steps is not None
    if ns.max_steps is None:
        ns.max_steps = TASK_DEFAULT_MAX_STEPS.get(ns.task, 25)
    ns._stall_patience_explicit = ns.stall_patience is not None
    if ns.stall_patience is None:
        ns.stall_patience = TASK_DEFAULT_STALL_PATIENCE.get(ns.task, DEFAULT_STALL_PATIENCE)
    ns._max_tokens_explicit = ns.max_tokens is not None
    if ns.max_tokens is None:
        ns.max_tokens = 256
    ns._need_system2_threshold_explicit = ns.need_system2_threshold is not None
    if ns.need_system2_threshold is None:
        ns.need_system2_threshold = 0.50
    if not 0.0 <= float(ns.need_system2_threshold) <= 1.0:
        parser.error("--need-system2-threshold must be in [0.0, 1.0]")
    return ns


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    task_names = (
        [t.strip() for t in args.tasks.split(",") if t.strip()]
        if args.tasks
        else [args.task]
    )
    seeds = (
        [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        if args.seeds
        else [int(args.seed)]
    )
    max_steps_override = args.max_steps if getattr(args, "_max_steps_explicit", False) else None
    stall_override = args.stall_patience if getattr(args, "_stall_patience_explicit", False) else None
    tasks: list[BenchmarkTaskSpec] = [
        build_task_spec(
            tname,
            seed=sd,
            max_steps=max_steps_override,
            stall_patience=stall_override,
            game_speed=args.game_speed,
            target_plates=args.target_plates,
            target_level=args.target_level,
        )
        for tname in task_names
        for sd in seeds
    ]
    enable_thinking: bool | None = None
    if args.enable_thinking == "true":
        enable_thinking = True
    elif args.enable_thinking == "false":
        enable_thinking = False
    post_thinking = json.loads(args.post_thinking_json) if args.post_thinking_json else None
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    formatters = [f.strip() for f in args.formatters.split(",") if f.strip()]
    memories = [m.strip() for m in args.memories.split(",") if m.strip()]

    mock_srv: MockSystemOneServer | None = None
    try:
        base_url = args.base_url
        s1_url = args.systemone_base_url
        if args.mock_server:
            mock_srv = MockSystemOneServer().start()
            base_url = mock_srv.base_url
            s1_url = mock_srv.base_url

        variants: list[ABVariantSpec] = []
        if args.variants:
            preset_names = expand_variant_preset_names(args.variants.split(","))
            max_tok_override = (
                args.max_tokens if getattr(args, "_max_tokens_explicit", False) else None
            )
            ns2_thresh_override = (
                args.need_system2_threshold
                if getattr(args, "_need_system2_threshold_explicit", False)
                else None
            )
            for pname in preset_names:
                variants.append(
                    build_variant_preset(
                        pname,
                        base_url=base_url,
                        model=args.model,
                        systemone_base_url=s1_url,
                        systemone_model=args.systemone_model,
                        api_key=args.api_key,
                        timeout=args.timeout,
                        max_tokens=max_tok_override,
                        need_system2_threshold=ns2_thresh_override,
                    )
                )
        else:
            for p in policies:
                for f in formatters:
                    for m in memories:
                        label = p if (len(formatters) == 1 and len(memories) == 1) else f"{p}__{f}__{m}"
                        variants.append(
                            ABVariantSpec(
                                label=label,
                                policy_type=p,
                                formatter_type=f,
                                memory_type=m,
                                base_url=base_url,
                                model=args.model,
                                systemone_base_url=s1_url,
                                systemone_model=args.systemone_model,
                                api_key=args.api_key,
                                confidence_threshold=args.confidence_threshold,
                                confidence_margin_threshold=args.confidence_margin_threshold,
                                stuck_threshold=args.stuck_threshold,
                                enable_need_system2=bool(args.enable_need_system2),
                                need_system2_threshold=float(args.need_system2_threshold),
                                max_candidates=args.max_candidates,
                                max_tokens=args.max_tokens,
                                enable_thinking=enable_thinking,
                                presence_penalty=args.presence_penalty,
                                reasoning_close_mode=args.reasoning_close_mode,
                                reserve_answer_tokens=args.reserve_answer_tokens,
                                answer_reserve_tokens=args.answer_reserve_tokens,
                                post_thinking=post_thinking,
                                candidate_constrained=bool(args.candidate_constrained),
                                max_tool_turns=args.max_tool_turns,
                                use_ai_coords=bool(args.use_ai_coords) or m == "ai_workspace",
                                timeout=args.timeout,
                            )
                        )

        out_json = args.out_json
        out_md = args.out_md
        save_trajectories_dir = args.save_trajectories_dir
        if args.campaign_dir:
            cdir = Path(args.campaign_dir)
            if out_json is None:
                out_json = str(cdir / "campaign_summary.json")
            if out_md is None:
                out_md = str(cdir / "campaign_summary.md")
            if save_trajectories_dir is None:
                save_trajectories_dir = str(cdir)

        if len(tasks) == 1:
            report = run_ab_benchmark(
                tasks[0],
                variants,
                parallel=args.parallel,
                save_trajectories_dir=save_trajectories_dir,
                render_replays_dir=args.render_replays_dir,
                render_mp4=bool(args.render_mp4),
                out_json=out_json,
                out_md=out_md,
            )
        else:
            jobs = [(t, v) for t in tasks for v in variants]
            report = run_parallel_benchmark(
                jobs,
                parallel=args.parallel,
                save_trajectories_dir=save_trajectories_dir,
                render_replays_dir=args.render_replays_dir,
                render_mp4=bool(args.render_mp4),
                out_json=out_json,
                out_md=out_md,
            )
        print(report["markdown_table"])
    finally:
        if mock_srv is not None:
            mock_srv.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
