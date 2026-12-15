"""Modular 3-layer agent harness for Factorio 2.1.25 A/B experiments (Clef-2 / Qwen4 / Rule-based).

Architecture (each layer independently swappable for fixed-seed A/B comparisons):
1. `ObservationFormatter`: Raw structured state JSON -> LLM prompt view
   - `CompactJsonFormatter`: compact token-efficient JSON digest
   - `DiffAndGridFormatter`: state/inventory diff + compact local ASCII 2D spatial grid
2. `ActionInterface` & `Policy`: decision policy & action-space schema/parser
   - `DefaultActionInterface`: `/clef2` action schema prompt + validation + JSON extraction
   - `RuleBasedPolicy`: deterministic scripted/callback policy
   - `OpenAIChatPolicy`: OpenAI-compatible `/v1/chat/completions` policy (e.g., Qwen4)
   - `Clef2OpenAIPolicy`: `/v1/chat/completions` + Clef-2 `/v1/systemone` judgment model
3. `MemoryHarness`: recent step history, observation diffs, and persistent goal/plan notes
   - `SlidingWindowMemory`: sliding window + inventory/production diff + mutable plan notes
   - `SummaryScratchpadMemory`: milestone tracker + compact window + mutable plan notes
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from .candidates import CandidateActionGenerator, CandidateSet
from .env import FactorioEnv
from .workspace import (
    AIWorkspace,
    AIWorkspaceMemory,
    WORKSPACE_TOOL_NAMES,
    WORKSPACE_TOOLS_PROMPT_ADDENDUM,
)

POST_THINKING_ALLOWED_KEYS = frozenset(
    {"temperature", "top_p", "min_p", "presence_penalty", "top_k"}
)
REASONING_CLOSE_MODES = frozenset({"soft", "hard"})

ALLOWED_ACTION_CMDS = frozenset(
    {
        "walk_to",
        "mine_nearest",
        "mine_entity",
        "clear_obstacles",
        "craft",
        "place_entity",
        "insert_item",
        "take_item",
        "set_recipe",
        "start_research",
        "wait_ticks",
        "stop_action",
    }
)

ACTION_SCHEMA_PROMPT = """You control a non-cheating character in Factorio 2.1.25.
Reply with ONE valid JSON object representing the next action (optionally include "plan_note": "<short memo>").
Available commands:
- {"cmd":"walk_to","x":<float>,"y":<float>,"radius":1.5,"max_ticks":1800}
- {"cmd":"mine_nearest","resource_name":"iron-ore|copper-ore|coal|stone|wood","count":<int>,"max_ticks":1200}
- {"cmd":"mine_entity","unit_number":<int>,"count":<int>,"max_ticks":1200}
- {"cmd":"clear_obstacles","x":<float>,"y":<float>,"radius":4.5,"max_count":8,"max_ticks":2400}
- {"cmd":"craft","recipe":"<recipe_name>","count":<int>,"max_ticks":3600}
- {"cmd":"place_entity","item":"<item_name>","x":<float>,"y":<float>,"direction":"north|east|south|west","find_non_colliding":true}
- {"cmd":"insert_item","unit_number":<int>,"item":"<item_name>","count":<int>,"inventory_type":"auto|fuel|input|chest"}
- {"cmd":"take_item","unit_number":<int>,"item":"<item_name>","count":<int>,"inventory_type":"auto|output|input|fuel|chest"}
- {"cmd":"set_recipe","unit_number":<int>,"recipe":"<recipe_name>"}
- {"cmd":"start_research","tech_name":"<tech_name>"}
- {"cmd":"wait_ticks","ticks":<int>}
- {"cmd":"stop_action"}
Return ONLY the JSON object."""

CANDIDATE_CONSTRAINED_SYSTEM_PROMPT = """You control a non-cheating character in Factorio 2.1.25.
You are given the current game observation, memory (including known_entities and known_resources), and a numbered list of LEGAL executable candidate actions [0..K-1].
Choose the single best candidate index to make direct progress toward the stated goal.
Reply with ONLY ONE valid JSON object of the exact form:
{"candidate_index": <int>, "plan_note": "<concise next subgoal in <= 15 words>"}
Rules:
- candidate_index MUST be an integer in [0, K-1].
- Do NOT invent new commands, coordinates, or fields outside this JSON object.
- Make plan_note concrete and actionable so subsequent steps stay aligned with your multi-step plan.
Return ONLY the JSON object."""


# ---------------------------------------------------------------------------
# Layer 3: MemoryHarness
# ---------------------------------------------------------------------------


def _dict_delta(prev: dict[str, Any], curr: dict[str, Any]) -> dict[str, int]:
    keys = set(prev.keys()) | set(curr.keys())
    diff: dict[str, int] = {}
    for k in sorted(keys):
        d = int(curr.get(k, 0)) - int(prev.get(k, 0))
        if d != 0:
            diff[k] = d
    return diff


class MemoryHarness(Protocol):
    name: str

    def reset(self, initial_state: dict[str, Any], goal: str = "") -> None: ...

    def record_step(self, step_record: dict[str, Any], next_state: dict[str, Any]) -> None: ...

    def get_recent_history(self) -> list[dict[str, Any]]: ...

    def get_last_diff(self) -> dict[str, Any]: ...

    def get_plan_notes(self) -> list[str]: ...

    def add_plan_note(self, note: str) -> None: ...

    def render_for_prompt(self) -> dict[str, Any]: ...


class SlidingWindowMemory:
    """Keeps recent N steps, inventory/production diffs, and bounded goal/plan scratchpad notes."""

    def __init__(self, *, window_size: int = 6, max_plan_notes: int = 8) -> None:
        if window_size < 0 or max_plan_notes < 0:
            raise ValueError("Memory limits must be non-negative")
        self.name = f"sliding_window_{window_size}"
        self.window_size = window_size
        self.max_plan_notes = max_plan_notes
        self._goal: str = ""
        self._history: list[dict[str, Any]] = []
        self._plan_notes: list[str] = []
        self._prev_inv: dict[str, int] = {}
        self._prev_prod: dict[str, int] = {}
        self._last_diff: dict[str, Any] = {}

    def reset(self, initial_state: dict[str, Any], goal: str = "") -> None:
        self._goal = goal
        self._history = []
        self._plan_notes = []
        self._prev_inv = dict(initial_state.get("agent", {}).get("inventory", {}))
        self._prev_prod = dict(initial_state.get("production_stats", {}).get("produced", {}))
        self._last_diff = {"inventory_delta": {}, "produced_delta": {}}

    def record_step(self, step_record: dict[str, Any], next_state: dict[str, Any]) -> None:
        curr_inv = dict(next_state.get("agent", {}).get("inventory", {}))
        curr_prod = dict(next_state.get("production_stats", {}).get("produced", {}))
        self._last_diff = {
            "inventory_delta": _dict_delta(self._prev_inv, curr_inv),
            "produced_delta": _dict_delta(self._prev_prod, curr_prod),
            "tick_delta": step_record.get("tick_delta", 0),
        }
        self._prev_inv = curr_inv
        self._prev_prod = curr_prod
        if self.window_size:
            self._history.append(step_record)
            del self._history[:-self.window_size]

    def get_recent_history(self) -> list[dict[str, Any]]:
        if self.window_size <= 0:
            return []
        return list(self._history[-self.window_size :])

    def get_last_diff(self) -> dict[str, Any]:
        return dict(self._last_diff)

    def get_plan_notes(self) -> list[str]:
        return list(self._plan_notes)

    def add_plan_note(self, note: str) -> None:
        cleaned = note.strip()
        if not cleaned or not self.max_plan_notes:
            return
        self._plan_notes.append(cleaned)
        if len(self._plan_notes) > self.max_plan_notes:
            self._plan_notes = self._plan_notes[-self.max_plan_notes :]

    def render_for_prompt(self) -> dict[str, Any]:
        recent = [
            {
                "step": h["step"],
                "action": h["action"],
                "ok": (h.get("action_result") or {}).get("ok"),
                "reason": (h.get("action_result") or {}).get("reason"),
                "tick_delta": h.get("tick_delta"),
            }
            for h in self.get_recent_history()
        ]
        return {
            "goal": self._goal,
            "plan_notes": self.get_plan_notes(),
            "last_diff": self.get_last_diff(),
            "recent_steps": recent,
        }


class SummaryScratchpadMemory(SlidingWindowMemory):
    """Tracks key progression milestones alongside a compact recent window and plan notes."""

    def __init__(self, *, window_size: int = 4, max_plan_notes: int = 8) -> None:
        super().__init__(window_size=window_size, max_plan_notes=max_plan_notes)
        self.name = f"summary_scratchpad_{window_size}"
        self._milestones: list[str] = []
        self._seen_milestones: set[str] = set()

    def reset(self, initial_state: dict[str, Any], goal: str = "") -> None:
        super().reset(initial_state, goal=goal)
        self._milestones = []
        self._seen_milestones = {
            f"produced:{name}" for name, count in self._prev_prod.items() if count > 0
        }

    def record_step(self, step_record: dict[str, Any], next_state: dict[str, Any]) -> None:
        super().record_step(step_record, next_state)
        tick = step_record.get("tick_after", 0)
        res = step_record.get("action_result") or {}
        if res.get("ok") and step_record.get("action", {}).get("cmd") == "place_entity":
            item = step_record["action"].get("item")
            key = f"placed:{item}"
            if key not in self._seen_milestones:
                self._seen_milestones.add(key)
                self._milestones.append(f"tick {tick}: placed {item}")
        for prod_item, delta in self._last_diff.get("produced_delta", {}).items():
            if delta > 0:
                key = f"produced:{prod_item}"
                if key not in self._seen_milestones:
                    self._seen_milestones.add(key)
                    self._milestones.append(f"tick {tick}: first produced {prod_item}")

    def render_for_prompt(self) -> dict[str, Any]:
        base = super().render_for_prompt()
        base["milestones"] = list(self._milestones)
        return base


class PersistentEntityRegistryMemory(SummaryScratchpadMemory):
    """SummaryScratchpadMemory extended with a persistent entity & resource cluster registry.

    Prevents Spatial Amnesia when the agent moves beyond Factorio's `entity_radius=64`
    observation window by retaining coordinates, status, inventories, and last-seen ticks
    for player-built structures and observed resource clusters, while pruning entities
    that are mined, destroyed, or absent within local visibility radius.
    """

    _ENTITY_PRIORITY: dict[str, int] = {
        "stone-furnace": 0,
        "steel-furnace": 0,
        "electric-furnace": 0,
        "burner-mining-drill": 1,
        "electric-mining-drill": 1,
        "assembling-machine-1": 2,
        "assembling-machine-2": 2,
        "lab": 3,
        "wooden-chest": 4,
        "iron-chest": 4,
        "steel-chest": 4,
        "red-chest": 5,
    }
    _MISSING_ENTITY_REASONS: frozenset[str] = frozenset(
        {"entity_not_found", "invalid_entity", "target_not_found"}
    )

    def __init__(
        self,
        *,
        window_size: int = 4,
        max_plan_notes: int = 8,
        max_known_entities: int = 32,
        max_known_resources: int = 8,
        visibility_prune_radius: float = 48.0,
    ) -> None:
        if max_known_entities < 0 or max_known_resources < 0 or visibility_prune_radius < 0:
            raise ValueError("Registry limits must be non-negative")
        super().__init__(window_size=window_size, max_plan_notes=max_plan_notes)
        self.name = f"persistent_registry_{window_size}"
        self.max_known_entities = max_known_entities
        self.max_known_resources = max_known_resources
        self.visibility_prune_radius = visibility_prune_radius
        self._entities: dict[int, dict[str, Any]] = {}
        self._resources: dict[tuple[str, int, int], dict[str, Any]] = {}

    @staticmethod
    def _clean_pos(pos: Mapping[str, Any]) -> dict[str, float]:
        return {
            "x": round(float(pos["x"]), 2),
            "y": round(float(pos["y"]), 2),
        }

    def _upsert_entity(self, entry: Mapping[str, Any], tick: int) -> None:
        un_raw = entry.get("unit_number")
        pos = entry.get("position")
        if un_raw is None or not isinstance(pos, Mapping) or "x" not in pos or "y" not in pos:
            return
        if entry.get("type") == "character":
            return
        un = int(un_raw)
        prev = self._entities.get(un, {})
        record: dict[str, Any] = {
            "unit_number": un,
            "name": str(entry.get("name") or prev.get("name") or "entity"),
            "position": self._clean_pos(pos),
            "last_seen_tick": int(tick),
        }
        etype = entry.get("type") or prev.get("type")
        if etype:
            record["type"] = str(etype)
        status = entry.get("status")
        if status is not None:
            record["status"] = str(status)
        elif "status" in prev:
            record["status"] = prev["status"]
        recipe = entry.get("recipe")
        if recipe:
            record["recipe"] = str(recipe)
        elif "recipe" in prev and "recipe" not in entry:
            record["recipe"] = prev["recipe"]
        invs = entry.get("inventories")
        if isinstance(invs, Mapping):
            compact_invs = {
                str(slot): {str(k): int(v) for k, v in items.items() if int(v) > 0}
                for slot, items in invs.items()
                if isinstance(items, Mapping) and any(int(v) > 0 for v in items.values())
            }
            if compact_invs:
                record["inventories"] = compact_invs
        elif "inventories" in prev and "status" not in entry:
            record["inventories"] = dict(prev["inventories"])
        self._entities[un] = record

    def _update_from_state(
        self,
        state: Mapping[str, Any],
        *,
        prune_missing_nearby: bool = False,
    ) -> None:
        tick = int(state.get("tick") or 0)
        raw_entities = state.get("nearby_entities")
        if isinstance(raw_entities, list):
            visible_uns: set[int] = set()
            for e in raw_entities:
                if not isinstance(e, Mapping):
                    continue
                un_raw = e.get("unit_number")
                pos = e.get("position")
                if un_raw is None or not isinstance(pos, Mapping) or "x" not in pos or "y" not in pos:
                    continue
                if e.get("type") == "character":
                    continue
                visible_uns.add(int(un_raw))
                self._upsert_entity(e, tick)

            if prune_missing_nearby and self.visibility_prune_radius > 0 and len(raw_entities) < 95:
                agent_pos = (state.get("agent") or {}).get("position")
                if isinstance(agent_pos, Mapping) and "x" in agent_pos and "y" in agent_pos:
                    ax, ay = float(agent_pos["x"]), float(agent_pos["y"])
                    to_remove: list[int] = []
                    for un, ent in self._entities.items():
                        if un in visible_uns:
                            continue
                        ep = ent.get("position") or {}
                        if "x" in ep and "y" in ep:
                            d = math.hypot(float(ep["x"]) - ax, float(ep["y"]) - ay)
                            if d <= self.visibility_prune_radius:
                                to_remove.append(un)
                    for un in to_remove:
                        self._entities.pop(un, None)

        raw_resources = state.get("nearby_resources")
        if isinstance(raw_resources, list):
            for r in raw_resources:
                if not isinstance(r, Mapping):
                    continue
                rname = str(r.get("name") or "")
                if not rname:
                    continue
                amount = r.get("total_amount")
                center = r.get("center") or r.get("nearest")
                nearest = r.get("nearest") or center
                if not isinstance(center, Mapping) or "x" not in center or "y" not in center:
                    continue
                if not isinstance(nearest, Mapping) or "x" not in nearest or "y" not in nearest:
                    continue
                bx = int(round(float(center["x"]) / 32.0))
                by = int(round(float(center["y"]) / 32.0))
                rkey = (rname, bx, by)
                if amount is not None and int(amount) <= 0:
                    self._resources.pop(rkey, None)
                    continue
                entry: dict[str, Any] = {
                    "name": rname,
                    "nearest": self._clean_pos(nearest),
                    "center": self._clean_pos(center),
                    "last_seen_tick": tick,
                }
                if amount is not None:
                    entry["total_amount"] = int(amount)
                self._resources[rkey] = entry

    def reset(self, initial_state: dict[str, Any], goal: str = "") -> None:
        super().reset(initial_state, goal=goal)
        self._entities = {}
        self._resources = {}
        self._update_from_state(initial_state, prune_missing_nearby=False)

    def record_step(self, step_record: dict[str, Any], next_state: dict[str, Any]) -> None:
        tick = int(step_record.get("tick_after") or next_state.get("tick") or 0)
        act = step_record.get("action") or {}
        res = step_record.get("action_result") or {}
        cmd = act.get("cmd")

        if cmd == "mine_entity" and res.get("ok") is True and act.get("unit_number") is not None:
            self._entities.pop(int(act["unit_number"]), None)
        elif (
            res.get("ok") is False
            and res.get("reason") in self._MISSING_ENTITY_REASONS
            and act.get("unit_number") is not None
        ):
            self._entities.pop(int(act["unit_number"]), None)
        elif cmd == "place_entity" and res.get("ok") is True:
            details = res.get("details") if isinstance(res.get("details"), Mapping) else {}
            item = act.get("item") or details.get("name")
            un = details.get("unit_number")
            pos = details.get("position")
            if un is not None and isinstance(pos, Mapping) and "x" in pos and "y" in pos:
                self._upsert_entity(
                    {
                        "unit_number": int(un),
                        "name": str(details.get("name") or item or "entity"),
                        "position": pos,
                    },
                    tick,
                )
            if item:
                mkey = f"placed:{item}"
                if mkey not in self._seen_milestones:
                    self._seen_milestones.add(mkey)
                    if un is not None and isinstance(pos, Mapping) and "x" in pos and "y" in pos:
                        cpos = self._clean_pos(pos)
                        self._milestones.append(
                            f"tick {tick}: placed {item} #{int(un)} at ({cpos['x']}, {cpos['y']})"
                        )
                    else:
                        self._milestones.append(f"tick {tick}: placed {item}")

        super().record_step(step_record, next_state)
        self._update_from_state(next_state, prune_missing_nearby=True)

    def get_known_entities(self) -> list[dict[str, Any]]:
        if self.max_known_entities <= 0:
            return []
        ordered = sorted(
            self._entities.values(),
            key=lambda e: (
                self._ENTITY_PRIORITY.get(str(e.get("name", "")), 50),
                -int(e.get("last_seen_tick", 0)),
                int(e["unit_number"]),
            ),
        )
        out: list[dict[str, Any]] = []
        for e in ordered[: self.max_known_entities]:
            item = dict(e)
            item["position"] = dict(e["position"])
            if "inventories" in e:
                item["inventories"] = {k: dict(v) for k, v in e["inventories"].items()}
            out.append(item)
        return out

    def get_known_resources(self) -> list[dict[str, Any]]:
        if self.max_known_resources <= 0:
            return []
        # Keep the freshest/largest cluster per resource type first, then remaining clusters.
        by_name: dict[str, list[dict[str, Any]]] = {}
        for r in self._resources.values():
            by_name.setdefault(str(r["name"]), []).append(r)
        selected: list[dict[str, Any]] = []
        overflow: list[dict[str, Any]] = []
        for rname in sorted(by_name.keys()):
            clusters = sorted(
                by_name[rname],
                key=lambda c: (-int(c.get("last_seen_tick", 0)), -int(c.get("total_amount", 0))),
            )
            selected.append(clusters[0])
            overflow.extend(clusters[1:])
        overflow.sort(
            key=lambda c: (-int(c.get("last_seen_tick", 0)), -int(c.get("total_amount", 0)), str(c["name"]))
        )
        ordered = (selected + overflow)[: self.max_known_resources]
        return [
            {
                "name": r["name"],
                "nearest": dict(r["nearest"]),
                "center": dict(r["center"]),
                "last_seen_tick": int(r["last_seen_tick"]),
                **({"total_amount": int(r["total_amount"])} if "total_amount" in r else {}),
            }
            for r in ordered
        ]

    def render_for_prompt(self) -> dict[str, Any]:
        base = super().render_for_prompt()
        compact_entities: list[dict[str, Any]] = []
        for e in self.get_known_entities():
            row: dict[str, Any] = {
                "unit_number": e["unit_number"],
                "name": e["name"],
                "position": e["position"],
                "last_seen_tick": e["last_seen_tick"],
            }
            if e.get("status"):
                row["status"] = e["status"]
            if e.get("inventories"):
                row["inventories"] = e["inventories"]
            compact_entities.append(row)
        compact_resources = [
            {
                "name": r["name"],
                "nearest": r["nearest"],
                "last_seen_tick": r["last_seen_tick"],
            }
            for r in self.get_known_resources()
        ]
        base["known_entities"] = compact_entities
        base["known_resources"] = compact_resources
        return base


# ---------------------------------------------------------------------------
# Layer 1: ObservationFormatter
# ---------------------------------------------------------------------------


def compact_state_for_prompt(state: dict[str, Any], *, max_entities: int = 25) -> dict[str, Any]:
    """Build a compact JSON-serializable state digest suitable for LLM prompts."""
    if max_entities < 0:
        raise ValueError("max_entities must be non-negative")
    agent = state.get("agent") or {}
    scenario = state.get("scenario_info") or {}
    digest: dict[str, Any] = {
        "tick": state.get("tick"),
        "surface": state.get("surface"),
        "scenario": {k: v for k, v in scenario.items() if k != "active_mods"},
        "agent": {
            "position": agent.get("position"),
            "health": agent.get("health"),
            "inventory": agent.get("inventory"),
            "crafting_queue_size": agent.get("crafting_queue_size"),
        },
        "nearby_resources": (state.get("nearby_resources") or [])[:12],
        "nearby_entities": (state.get("nearby_entities") or [])[:max_entities],
        "production_stats": state.get("production_stats", {}),
        "research": state.get("research", {}),
        "last_action_result": state.get("last_action_result"),
    }
    if state.get("tech_tree"):
        digest["tech_tree"] = state["tech_tree"]
    if state.get("available_technologies"):
        digest["available_technologies"] = state["available_technologies"]
    if state.get("nearby_water"):
        digest["nearby_water"] = state["nearby_water"]
    if state.get("nearby_wood"):
        digest["nearby_wood"] = state["nearby_wood"]
    if state.get("force_entity_summary"):
        digest["force_entity_summary"] = state["force_entity_summary"]
    return digest


class ObservationFormatter(Protocol):
    name: str

    def format_payload(
        self,
        state: dict[str, Any],
        memory: MemoryHarness,
        *,
        goal: str,
        step_idx: int,
    ) -> dict[str, Any]: ...

    def format_prompt_text(
        self,
        state: dict[str, Any],
        memory: MemoryHarness,
        *,
        goal: str,
        step_idx: int,
    ) -> str: ...


class CompactJsonFormatter:
    """Default formatter: emits compact single-line structured JSON for minimal token usage."""

    def __init__(self, *, max_entities: int = 25) -> None:
        if max_entities < 0:
            raise ValueError("max_entities must be non-negative")
        self.name = "compact_json"
        self.max_entities = max_entities

    def format_payload(
        self,
        state: dict[str, Any],
        memory: MemoryHarness,
        *,
        goal: str,
        step_idx: int,
    ) -> dict[str, Any]:
        return {
            "step": step_idx,
            "goal": goal,
            "observation": compact_state_for_prompt(state, max_entities=self.max_entities),
            "memory": memory.render_for_prompt(),
        }

    def format_prompt_text(
        self,
        state: dict[str, Any],
        memory: MemoryHarness,
        *,
        goal: str,
        step_idx: int,
    ) -> str:
        payload = self.format_payload(state, memory, goal=goal, step_idx=step_idx)
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


class DiffAndGridFormatter:
    """A/B comparison formatter: renders state diffs + a compact local 2D ASCII grid map."""

    _RES_SYMBOLS = {
        "iron-ore": "I",
        "copper-ore": "C",
        "coal": "K",
        "stone": "S",
        "uranium-ore": "U",
    }

    def __init__(self, *, grid_radius: int = 24, cell_size: int = 4) -> None:
        if grid_radius < 0 or cell_size <= 0 or grid_radius // cell_size > 256:
            raise ValueError("Invalid grid radius or cell size")
        self.name = f"diff_and_grid_r{grid_radius}_c{cell_size}"
        self.grid_radius = grid_radius
        self.cell_size = cell_size

    def _render_ascii_grid(self, state: dict[str, Any]) -> str:
        pos = state.get("agent", {}).get("position") or {"x": 0.0, "y": 0.0}
        ax, ay = float(pos.get("x", 0.0)), float(pos.get("y", 0.0))
        half = self.grid_radius // self.cell_size
        size = 2 * half + 1
        grid = [["." for _ in range(size)] for _ in range(size)]

        def plot(px: float, py: float, ch: str) -> None:
            gx = int(round((px - ax) / self.cell_size)) + half
            gy = int(round((py - ay) / self.cell_size)) + half
            if 0 <= gx < size and 0 <= gy < size:
                grid[gy][gx] = ch

        for r in state.get("nearby_resources", []):
            sym = self._RES_SYMBOLS.get(r.get("name", ""), "R")
            near = r.get("nearest") or r.get("center") or {}
            if "x" in near and "y" in near:
                plot(float(near["x"]), float(near["y"]), sym)

        water = state.get("nearby_water")
        if isinstance(water, Mapping):
            wn = water.get("nearest") or {}
            if "x" in wn and "y" in wn:
                plot(float(wn["x"]), float(wn["y"]), "W")

        for e in state.get("nearby_entities", []):
            ep = e.get("position") or {}
            if "x" in ep and "y" in ep:
                ename = e.get("name", "")
                ch = "D" if ename == "red-chest" else ("F" if "furnace" in ename else "E")
                plot(float(ep["x"]), float(ep["y"]), ch)

        grid[half][half] = "@"
        return "\n".join("".join(row) for row in grid)

    def format_payload(
        self,
        state: dict[str, Any],
        memory: MemoryHarness,
        *,
        goal: str,
        step_idx: int,
    ) -> dict[str, Any]:
        return {
            "step": step_idx,
            "goal": goal,
            "observation": compact_state_for_prompt(state),
            "memory": memory.render_for_prompt(),
            "local_grid": self._render_ascii_grid(state),
        }

    def format_prompt_text(
        self,
        state: dict[str, Any],
        memory: MemoryHarness,
        *,
        goal: str,
        step_idx: int,
    ) -> str:
        digest = compact_state_for_prompt(state)
        mem = memory.render_for_prompt()
        grid = self._render_ascii_grid(state)
        lines = [
            f"STEP {step_idx} | TICK {digest['tick']} | GOAL: {goal}",
            f"AGENT: pos={digest['agent']['position']} hp={digest['agent']['health']} inv={digest['agent']['inventory']}",
            f"DIFF: {json.dumps(mem.get('last_diff', {}), separators=(',', ':'))}",
            f"LOCAL MAP (@=agent, I=iron, C=copper, K=coal, S=stone, W=water, F=furnace, D=delivery, E=entity, 1cell={self.cell_size}t):",
            grid,
            f"SCENARIO: {json.dumps(digest['scenario'], separators=(',', ':'))}",
            f"RESEARCH: {json.dumps(digest['research'], separators=(',', ':'))}",
        ]
        if digest.get("tech_tree"):
            lines.append(f"TECH_TREE: {json.dumps(digest['tech_tree'], separators=(',', ':'))}")
        if digest.get("available_technologies"):
            lines.append(
                f"AVAILABLE_TECHNOLOGIES: {json.dumps(digest['available_technologies'], separators=(',', ':'))}"
            )
        lines.append(f"RESOURCES: {json.dumps(digest['nearby_resources'], separators=(',', ':'))}")
        if digest.get("nearby_water"):
            lines.append(f"WATER: {json.dumps(digest['nearby_water'], separators=(',', ':'))}")
        if digest.get("nearby_wood"):
            lines.append(f"WOOD: {json.dumps(digest['nearby_wood'], separators=(',', ':'))}")
        lines.extend(
            [
                f"ENTITIES: {json.dumps(digest['nearby_entities'], separators=(',', ':'))}",
                f"PRODUCTION: {json.dumps(digest['production_stats'], separators=(',', ':'))}",
                f"MEMORY: {json.dumps(mem, separators=(',', ':'))}",
            ]
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Layer 2: ActionInterface & Policy
# ---------------------------------------------------------------------------


def extract_json_action(text: str, *, allowed_cmds: frozenset[str] = ALLOWED_ACTION_CMDS) -> dict[str, Any]:
    """Extract a JSON action dict from LLM text output (handling <think> and markdown fences)."""
    if not isinstance(text, str):
        raise ValueError("Expected text from model")
    cleaned = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", text, flags=re.I | re.S).strip()
    if re.search(r"</?think\b", cleaned, re.I):
        raise ValueError("Incomplete reasoning block")
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start or cleaned[:start].rstrip().endswith("["):
        raise ValueError("Expected one JSON object")
    obj = json.loads(cleaned[start:end + 1])
    return _normalize_action(obj, allowed_cmds)


def parse_candidate_selection_response(
    raw_text: str,
    candidate_set: CandidateSet,
) -> tuple[int, dict[str, Any], str | None]:
    """Parse Candidate-Constrained S2 JSON `{"candidate_index": int, "plan_note": str}`
    (or an explicit exact-coordinate `place_entity` for an item already legal in `candidate_set`).
    """
    if not isinstance(raw_text, str):
        raise ValueError("Expected text from model")
    if len(candidate_set) == 0:
        raise ValueError("CandidateSet is empty")
    cleaned = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", raw_text, flags=re.I | re.S).strip()
    if re.search(r"</?think\b", cleaned, re.I):
        raise ValueError("Incomplete reasoning block")
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start or cleaned[:start].rstrip().endswith("["):
        raise ValueError("Expected one JSON object with candidate_index")
    obj = json.loads(cleaned[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object for candidate selection")
    json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")

    raw_note = obj.get("plan_note")
    plan_note: str | None = None
    if raw_note is not None:
        note_str = raw_note if isinstance(raw_note, str) else str(raw_note)
        note_str = note_str.strip()
        if note_str:
            plan_note = note_str[:200]

    # Allow precise coordinate/direction `place_entity` override ONLY for an item already
    # legally placeable in `candidate_set` (enables S2 `run_python` 2D layout placement).
    if "candidate_index" not in obj and obj.get("cmd") == "place_entity":
        item = obj.get("item")
        matching_idx = next(
            (
                i
                for i, c in enumerate(candidate_set.candidates)
                if c.action.get("cmd") == "place_entity" and c.action.get("item") == item
            ),
            None,
        )
        if matching_idx is None:
            raise ValueError(
                f"Custom place_entity item {item!r} is not legally placeable in current candidate_set"
            )
        x = obj.get("x")
        y = obj.get("y")
        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or not isinstance(x, (int, float))
            or not isinstance(y, (int, float))
            or not (math.isfinite(float(x)) and math.isfinite(float(y)))
        ):
            raise ValueError("Custom place_entity requires finite numeric x and y")
        direction = str(obj.get("direction", "north")).strip().lower()
        if direction not in {"north", "east", "south", "west"}:
            raise ValueError(f"Unsupported place_entity direction: {direction!r}")
        find_nc = obj.get("find_non_colliding", False)
        if not isinstance(find_nc, bool):
            raise ValueError("find_non_colliding must be boolean")
        custom_action: dict[str, Any] = {
            "cmd": "place_entity",
            "item": str(item),
            "x": round(float(x), 2),
            "y": round(float(y), 2),
            "direction": direction,
            "find_non_colliding": find_nc,
        }
        if "search_radius" in obj and isinstance(obj["search_radius"], (int, float)) and not isinstance(obj["search_radius"], bool):
            custom_action["search_radius"] = max(1, min(8, int(obj["search_radius"])))
        return matching_idx, custom_action, plan_note

    # Also allow explicit non-cheating `clear_obstacles` at computed coordinates (x, y)
    if "candidate_index" not in obj and obj.get("cmd") == "clear_obstacles":
        x = obj.get("x")
        y = obj.get("y")
        if (
            isinstance(x, bool)
            or isinstance(y, bool)
            or not isinstance(x, (int, float))
            or not isinstance(y, (int, float))
            or not (math.isfinite(float(x)) and math.isfinite(float(y)))
        ):
            raise ValueError("clear_obstacles requires finite numeric x and y")
        rad = obj.get("radius", 4.5)
        if isinstance(rad, bool) or not isinstance(rad, (int, float)) or not math.isfinite(float(rad)):
            rad = 4.5
        rad_f = max(0.5, min(12.0, float(rad)))
        mc = obj.get("max_count", obj.get("count", 8))
        if isinstance(mc, bool) or not isinstance(mc, int):
            mc = 8
        mc_i = max(1, min(32, int(mc)))
        custom_clear: dict[str, Any] = {
            "cmd": "clear_obstacles",
            "x": round(float(x), 2),
            "y": round(float(y), 2),
            "radius": round(rad_f, 2),
            "max_count": mc_i,
            "max_ticks": max(1800, mc_i * 240 + 600),
        }
        matching_clear_idx = next(
            (i for i, c in enumerate(candidate_set.candidates) if c.action.get("cmd") == "clear_obstacles"),
            0,
        )
        return matching_clear_idx, custom_clear, plan_note

    if "candidate_index" not in obj:
        raise ValueError("Missing required field 'candidate_index'")
    idx = obj["candidate_index"]
    if type(idx) is not int:
        raise ValueError(f"candidate_index must be an integer, got {idx!r}")
    if not 0 <= idx < len(candidate_set):
        raise ValueError(f"candidate_index {idx} out of range [0, {len(candidate_set) - 1}]")
    selected_action = dict(candidate_set.candidates[idx].action)
    return idx, selected_action, plan_note


def parse_workspace_tool_call(
    raw_text: str,
    *,
    openai_tool_calls: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Detect a workspace tool call from either OpenAI `tool_calls` or JSON text content.

    Returns `(tool_name, args_dict)` if the assistant requested a workspace tool, or `None`
    if the response appears to be a final game action (or non-tool text).
    """
    if openai_tool_calls:
        first = openai_tool_calls[0]
        if isinstance(first, Mapping):
            fn = first.get("function")
            if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
                name = fn["name"].strip()
                if name in WORKSPACE_TOOL_NAMES:
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        args_obj = json.loads(raw_args) if raw_args.strip() else {}
                    elif isinstance(raw_args, Mapping):
                        args_obj = dict(raw_args)
                    else:
                        raise ValueError("Invalid tool_call arguments type")
                    if not isinstance(args_obj, dict):
                        raise ValueError("Tool arguments must be a JSON object")
                    return name, args_obj

    if not isinstance(raw_text, str) or not raw_text.strip():
        return None
    cleaned = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", raw_text, flags=re.I | re.S).strip()
    if re.search(r"</?think\b", cleaned, re.I):
        return None
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start or cleaned[:start].rstrip().endswith("["):
        return None
    try:
        obj = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None

    # Format A: {"tool": "write_note", "args": {...}}
    if "tool" in obj and isinstance(obj["tool"], str):
        tname = obj["tool"].strip()
        if tname in WORKSPACE_TOOL_NAMES:
            raw_args = obj.get("args", obj.get("arguments"))
            if raw_args is None:
                # Allow flat inline fields when args object omitted
                args_dict = {
                    k: v for k, v in obj.items() if k not in {"tool", "args", "arguments"}
                }
            elif isinstance(raw_args, Mapping):
                args_dict = dict(raw_args)
            else:
                raise ValueError("tool args must be a JSON object")
            return tname, args_dict

    # Format B: {"tool_call": {"name": "run_python", "arguments": {...}}}
    tc = obj.get("tool_call")
    if isinstance(tc, Mapping) and isinstance(tc.get("name"), str):
        tname = tc["name"].strip()
        if tname in WORKSPACE_TOOL_NAMES:
            raw_args = tc.get("arguments", tc.get("args", {}))
            if isinstance(raw_args, str):
                args_dict = json.loads(raw_args) if raw_args.strip() else {}
            elif isinstance(raw_args, Mapping):
                args_dict = dict(raw_args)
            else:
                raise ValueError("tool_call arguments must be a JSON object")
            return tname, args_dict

    return None


def _normalize_action(action: Any, allowed: frozenset[str]) -> dict[str, Any]:
    if not isinstance(action, dict):
        raise ValueError("Expected an action object")
    obj = dict(action)
    cmd = obj.get("cmd", obj.get("action"))
    if not isinstance(cmd, str) or cmd not in allowed or obj.get("action", cmd) != cmd:
        raise ValueError(f"Disallowed or missing action cmd: {cmd!r}")
    obj.pop("action", None)
    obj["cmd"] = cmd
    # JSON decoders may accept NaN, infinities and unpaired surrogate escapes.
    json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return obj


class ActionInterface(Protocol):
    name: str
    system_prompt: str

    def parse_response(self, raw_text: str) -> tuple[dict[str, Any], str | None]:
        """Parse model text into `(action_dict, optional_plan_note)`."""
        ...

    def validate_action(self, action: dict[str, Any]) -> dict[str, Any]: ...


class DefaultActionInterface:
    """Standard `/clef2` action space schema, parser, and validator."""

    def __init__(
        self,
        *,
        allowed_cmds: frozenset[str] = ALLOWED_ACTION_CMDS,
        system_prompt: str = ACTION_SCHEMA_PROMPT,
    ) -> None:
        self.name = "clef2_v1_actions"
        self.allowed_cmds = allowed_cmds
        self.system_prompt = system_prompt

    def validate_action(self, action: dict[str, Any]) -> dict[str, Any]:
        obj = _normalize_action(action, self.allowed_cmds)
        required = {
            "walk_to": ("x", "y"), "place_entity": ("item", "x", "y"),
            "mine_nearest": ("resource_name",), "mine_entity": ("unit_number",),
            "clear_obstacles": ("x", "y"),
            "insert_item": ("unit_number", "item", "count"),
            "take_item": ("unit_number", "item", "count"),
            "craft": ("recipe",), "set_recipe": ("unit_number", "recipe"),
            "start_research": ("tech_name",), "wait_ticks": ("ticks",),
        }
        for key in required.get(obj["cmd"], ()):
            if key not in obj:
                raise ValueError(f"Missing action field {key}")
        limits = {"x": (-1000000, 1000000), "y": (-1000000, 1000000),
                  "radius": (0, 512), "search_radius": (0.01, 512)}
        for key, (low, high) in limits.items():
            if key in obj and (type(obj[key]) not in (float, int) or not low <= obj[key] <= high):
                raise ValueError(f"Invalid number for {key}")
        for key, high in (("unit_number", 2**32 - 1), ("count", 1000000),
                          ("max_count", 64),
                          ("max_ticks", 2**31 - 1), ("ticks", 2**31 - 1)):
            low = 0 if key == "ticks" else 1
            if key in obj and (type(obj[key]) is not int or not low <= obj[key] <= high):
                raise ValueError(f"Invalid integer for {key}")
        for key in ("recipe", "item", "resource_name", "tech_name", "inventory_type"):
            if key in obj and not isinstance(obj[key], str):
                raise ValueError(f"Invalid string for {key}")
        obj.pop("plan_note", None)
        return obj

    def parse_response(self, raw_text: str) -> tuple[dict[str, Any], str | None]:
        parsed = extract_json_action(raw_text, allowed_cmds=self.allowed_cmds)
        plan_note = parsed.pop("plan_note", None)
        if plan_note is not None and not isinstance(plan_note, str):
            plan_note = str(plan_note)
        return self.validate_action(parsed), plan_note


class Policy(Protocol):
    def select_action(
        self,
        state: dict[str, Any],
        step_idx: int,
        history: list[dict[str, Any]],
        *,
        memory: MemoryHarness | None = None,
        formatter: ObservationFormatter | None = None,
    ) -> dict[str, Any] | None:
        """Return next action dict or None to stop the episode."""
        ...


class RuleBasedPolicy:
    """Deterministic policy backed either by a fixed action list or a Python callback."""

    def __init__(
        self,
        *,
        actions: Sequence[dict[str, Any]] | None = None,
        fn: Callable[[dict[str, Any], int, list[dict[str, Any]]], dict[str, Any] | None] | None = None,
        name: str = "rule_based",
    ) -> None:
        if (actions is None) == (fn is None):
            raise ValueError("Provide exactly one of `actions` or `fn`.")
        self.name = name
        self._actions = list(actions) if actions is not None else None
        self._fn = fn

    def select_action(
        self,
        state: dict[str, Any],
        step_idx: int,
        history: list[dict[str, Any]],
        *,
        memory: MemoryHarness | None = None,
        formatter: ObservationFormatter | None = None,
    ) -> dict[str, Any] | None:
        if self._actions is not None:
            if step_idx >= len(self._actions):
                return None
            return dict(self._actions[step_idx])
        assert self._fn is not None
        return self._fn(state, step_idx, history)


@dataclass
class Clef2PolicyConfig:
    base_url: str = field(default_factory=lambda: os.environ.get("SHELF_OPENAI_URL", "http://127.0.0.1:8000"))
    model: str = "clef-2"
    api_key: str = "EMPTY"
    goal: str = "Bootstrap smelting and produce iron-plate."
    chat_path: str = "/v1/chat/completions"
    systemone_path: str = "/v1/systemone"
    use_systemone: bool = False
    systemone_mode: str = "hybrid"  # "system1" (pure Clef-2) or "hybrid" (System1 gate -> System2 chat)
    systemone_model: str | None = None
    systemone_base_url: str | None = field(default_factory=lambda: os.environ.get("SHELF_SYSTEMONE_URL"))
    systemone_api_key: str | None = field(default=None, repr=False)
    confidence_threshold: float = 0.60
    confidence_margin_threshold: float = 0.0
    stuck_threshold: float = 0.70
    enable_need_system2: bool = False
    need_system2_threshold: float = 0.50
    max_candidates: int = 16
    static_rules: str | None = None
    strict_systemone_response: bool = False
    temperature: float = 0.0
    max_tokens: int = 256
    enable_thinking: bool | None = None
    presence_penalty: float | None = None
    reasoning_close_mode: str | None = None  # "soft" or "hard" (shelf OpenAI API; never hard reasoning_budget_tokens)
    reserve_answer_tokens: bool | None = None
    answer_reserve_tokens: int | None = None
    post_thinking: dict[str, Any] | None = None
    candidate_constrained: bool = False
    enable_workspace_tools: bool = False
    max_tool_turns: int = 3
    use_ai_coords: bool = False
    timeout: float = 60.0
    extra_headers: dict[str, str] = field(default_factory=dict)
    parse_retries: int = 1

    def __post_init__(self) -> None:
        if self.parse_retries < 0:
            raise ValueError("parse_retries must be non-negative")
        if self.systemone_mode not in {"system1", "hybrid"}:
            raise ValueError(f"Unsupported systemone_mode: {self.systemone_mode!r}")
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0.0, 1.0]")
        if not 0.0 <= self.confidence_margin_threshold <= 1.0:
            raise ValueError("confidence_margin_threshold must be in [0.0, 1.0]")
        if not 0.0 <= self.stuck_threshold <= 1.0:
            raise ValueError("stuck_threshold must be in [0.0, 1.0]")
        if (
            isinstance(self.need_system2_threshold, bool)
            or not isinstance(self.need_system2_threshold, (int, float))
            or not math.isfinite(float(self.need_system2_threshold))
            or not 0.0 <= float(self.need_system2_threshold) <= 1.0
        ):
            raise ValueError("need_system2_threshold must be in [0.0, 1.0]")
        if not 1 <= self.max_candidates <= 64:
            raise ValueError("max_candidates must be in [1, 64]")
        if self.presence_penalty is not None:
            if (
                isinstance(self.presence_penalty, bool)
                or not isinstance(self.presence_penalty, (int, float))
                or not math.isfinite(float(self.presence_penalty))
                or not -2.0 <= float(self.presence_penalty) <= 2.0
            ):
                raise ValueError("presence_penalty must be a finite number in [-2.0, 2.0]")
        if self.reasoning_close_mode is not None:
            if self.reasoning_close_mode not in REASONING_CLOSE_MODES:
                raise ValueError(
                    f"reasoning_close_mode must be one of {sorted(REASONING_CLOSE_MODES)}, "
                    f"got {self.reasoning_close_mode!r}"
                )
        if self.answer_reserve_tokens is not None:
            if isinstance(self.answer_reserve_tokens, bool) or not isinstance(
                self.answer_reserve_tokens, int
            ) or self.answer_reserve_tokens < 0:
                raise ValueError("answer_reserve_tokens must be a non-negative integer")
        if self.post_thinking is not None:
            if not isinstance(self.post_thinking, Mapping) or not self.post_thinking:
                raise ValueError("post_thinking must be a non-empty mapping")
            unknown = set(self.post_thinking.keys()) - POST_THINKING_ALLOWED_KEYS
            if unknown:
                raise ValueError(f"Unsupported post_thinking keys: {sorted(unknown)}")
            if "presence_penalty" in self.post_thinking:
                pp = self.post_thinking["presence_penalty"]
                if (
                    isinstance(pp, bool)
                    or not isinstance(pp, (int, float))
                    or not math.isfinite(float(pp))
                    or not -2.0 <= float(pp) <= 2.0
                ):
                    raise ValueError("post_thinking.presence_penalty must be in [-2.0, 2.0]")
        if self.max_tool_turns < 0:
            raise ValueError("max_tool_turns must be non-negative")


SYSTEMONE_STATIC_RULES = (
    "You control a non-cheating character in Factorio 2.1.25. "
    "Gather raw resources (stone, iron-ore, copper-ore, coal), craft/place furnaces and drills, "
    "fuel burners, smelt ores into plates, collect outputs, and deliver scenario items into red-chest targets when required. "
    "Choose legal executable actions consistent with the goal and current phase."
)

SYSTEMONE_ACTION_SPEC: dict[str, str] = {
    "walk_to": "Move character toward (x, y) within radius.",
    "mine_nearest": "Walk to and hand-mine nearest resource patch.",
    "mine_entity": "Hand-mine an existing entity by unit_number.",
    "clear_obstacles": "Walk to and hand-mine natural trees/rocks around (x, y) within radius.",
    "craft": "Hand-craft enabled recipe from inventory ingredients.",
    "place_entity": "Place inventory item near (x, y) within build_distance.",
    "insert_item": "Insert inventory item into reachable entity (fuel/input/chest).",
    "take_item": "Collect items from reachable entity output/chest.",
    "set_recipe": "Configure recipe on a reachable assembling machine.",
    "start_research": "Queue an unlocked technology for research.",
    "wait_ticks": "Advance simulation ticks while machines smelt or delivery chests process.",
    "stop_action": "Cancel current ongoing action.",
}

SYSTEMONE_PHASE_CRITERIA: dict[str, str] = {
    "gather_raw": "Collecting raw resources (stone, iron-ore, copper-ore, coal, wood) needed for crafting or smelting.",
    "bootstrap_smelt": "Crafting/placing a furnace, fueling it, loading ore, waiting for smelting, or collecting plates.",
    "automate": "Building or feeding mining drills, assembling machines, belts, inserters, power, or research.",
    "deliver": "Moving toward or inserting required items into scenario delivery chests, or waiting for chest pickup.",
}

SYSTEMONE_STUCK_CRITERIA: dict[str, str] = {
    "true": "The agent is stuck, repeating failed actions, or making no progress and needs intervention.",
    "false": "The agent is making normal progress with executable actions.",
}

SYSTEMONE_NEED_SYSTEM2_CRITERIA: dict[str, str] = {
    "true": (
        "Yes — escalate to System 2: multi-step planning, recipe/ingredient math via Python, "
        "2D spatial layout/fluid/power placement, tech/research strategy, or ambiguous trade-off "
        "requiring System 2."
    ),
    "false": (
        "No — System 1 can execute immediately: straightforward local tactical action such as "
        "continuing mining, walking to a known target, refueling/collecting from an active "
        "machine, or simple direct craft."
    ),
}

SYSTEMONE_PROGRESS_CRITERIA: list[str] = [
    "No progress yet",
    "Basic resources gathered",
    "Smelting or core production operational",
    "Goal nearly complete or complete",
]

OFFICIAL_SYSTEMONE_QUESTION_TYPES = frozenset({"noul", "choice", "score"})


def _is_finite_prob(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value)) and 0.0 <= float(value) <= 1.0


def build_systemone_request(
    *,
    model: str,
    goal: str,
    step_idx: int,
    observation_digest: Mapping[str, Any],
    memory_view: Mapping[str, Any],
    candidate_set: CandidateSet,
    static_rules: str | None = None,
    local_grid: str | None = None,
    enable_need_system2: bool = False,
) -> dict[str, Any]:
    """Build an official Cloudflare/clef-2 `/v1/systemone` request `{model, state, questions}`.

    `state` separates invariant `a_static` (alphabetically first under `sort_keys=True`) from
    per-step `b_dynamic` to maximize Prefix Cache + `ClefHiddenCache` hit rates.
    """
    if not isinstance(model, str) or not model:
        raise ValueError("model must be a non-empty string")
    if len(candidate_set) == 0:
        raise ValueError("candidate_set must contain at least one legal candidate")

    a_static = {
        "action_schema": SYSTEMONE_ACTION_SPEC,
        "game": "Factorio 2.1.25 (non-cheating character)",
        "goal": goal,
        "rules": static_rules if static_rules is not None else SYSTEMONE_STATIC_RULES,
    }
    b_dynamic: dict[str, Any] = {
        "step": step_idx,
        "tick": observation_digest.get("tick"),
        "surface": observation_digest.get("surface"),
        "scenario": observation_digest.get("scenario"),
        "agent": observation_digest.get("agent"),
        "nearby_resources": observation_digest.get("nearby_resources"),
        "nearby_entities": observation_digest.get("nearby_entities"),
        "production_stats": observation_digest.get("production_stats"),
        "research": observation_digest.get("research"),
        "last_action_result": observation_digest.get("last_action_result"),
        "memory": dict(memory_view),
        "candidates": candidate_set.summary_list(),
    }
    if observation_digest.get("tech_tree"):
        b_dynamic["tech_tree"] = observation_digest["tech_tree"]
    if observation_digest.get("available_technologies"):
        b_dynamic["available_technologies"] = observation_digest["available_technologies"]
    if observation_digest.get("nearby_water"):
        b_dynamic["nearby_water"] = observation_digest["nearby_water"]
    if observation_digest.get("nearby_wood"):
        b_dynamic["nearby_wood"] = observation_digest["nearby_wood"]
    if local_grid is not None:
        b_dynamic["local_grid"] = local_grid

    questions = {
        "next_action": {
            "type": "choice",
            "instructions": (
                "Choose the single best executable candidate action from the legal list "
                "to make direct progress toward the goal."
            ),
            "criteria": candidate_set.criteria,
        },
        "phase": {
            "type": "choice",
            "instructions": (
                "Identify the current high-level phase based on inventory, nearby entities, "
                "production stats, and scenario requirements."
            ),
            "criteria": dict(SYSTEMONE_PHASE_CRITERIA),
        },
        "stuck_or_looping": {
            "type": "noul",
            "instructions": (
                "Is the agent stuck, repeating failed actions, or looping without progress "
                "based on recent_steps and last_action_result?"
            ),
            "criteria": dict(SYSTEMONE_STUCK_CRITERIA),
        },
        "plan_progress": {
            "type": "score",
            "instructions": "Rate overall progress toward the stated goal.",
            "criteria": list(SYSTEMONE_PROGRESS_CRITERIA),
        },
    }
    if enable_need_system2:
        questions["need_system2"] = {
            "type": "noul",
            "instructions": (
                "Does this step require System 2 (multi-step planning, recipe/ingredient math "
                "via Python, 2D spatial layout/fluid/power placement, tech/research strategy, "
                "or ambiguous trade-off) rather than immediate System 1 local tactical execution?"
            ),
            "criteria": dict(SYSTEMONE_NEED_SYSTEM2_CRITERIA),
        }

    req = {
        "model": model,
        "state": {
            "a_static": a_static,
            "b_dynamic": b_dynamic,
        },
        "questions": questions,
    }
    validate_systemone_request(req)
    return req


def validate_systemone_request(request: Mapping[str, Any]) -> None:
    """Validate conformance to official Cloudflare/clef-2 `/v1/systemone` request schema."""
    if not isinstance(request, Mapping):
        raise ValueError("SystemOne request must be a JSON object")
    model = request.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("SystemOne request requires non-empty string 'model'")
    if "state" not in request:
        raise ValueError("SystemOne request requires 'state'")
    questions = request.get("questions")
    if not isinstance(questions, Mapping) or not questions:
        raise ValueError("SystemOne request requires non-empty 'questions' object")
    for qid, q in questions.items():
        if not isinstance(qid, str) or not qid or not isinstance(q, Mapping):
            raise ValueError(f"Invalid question entry: {qid!r}")
        qtype = q.get("type")
        if qtype not in OFFICIAL_SYSTEMONE_QUESTION_TYPES:
            raise ValueError(f"{qid}: unsupported question type {qtype!r}")
        criteria = q.get("criteria")
        if qtype == "choice":
            if not isinstance(criteria, Mapping) or not criteria:
                raise ValueError(f"{qid}: choice question requires non-empty criteria object")
        elif qtype == "score":
            if not isinstance(criteria, list) or not criteria:
                raise ValueError(f"{qid}: score question requires non-empty criteria list")
        elif qtype == "noul" and criteria is not None:
            if not isinstance(criteria, Mapping):
                raise ValueError(f"{qid}: noul criteria must be an object when provided")


@dataclass(frozen=True)
class SystemOneJudgment:
    """Parsed official `/v1/systemone` response bound to a `CandidateSet`."""

    model: str
    selected_key: str
    selected_action: dict[str, Any]
    confidence: float
    top_candidates: list[dict[str, Any]]
    phase: str | None
    phase_confidence: float | None
    is_stuck: bool
    stuck_probability: float
    plan_progress_score: float | None
    plan_progress_confidence: float | None
    input_tokens: int
    output_tokens: int
    top1_top2_margin: float = 1.0
    need_system2_probability: float | None = None
    needs_system2: bool = False

    def to_dict(
        self,
        *,
        decision_source: str,
        fallback_reason: str | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model": self.model,
            "decision_source": decision_source,
            "next_action": {
                "choice": self.selected_key,
                "confidence": round(self.confidence, 4),
                "top1_top2_margin": round(self.top1_top2_margin, 4),
                "top_candidates": self.top_candidates,
            },
            "phase": {
                "choice": self.phase,
                "confidence": round(self.phase_confidence, 4)
                if self.phase_confidence is not None
                else None,
            },
            "stuck_or_looping": {
                "is_stuck": self.is_stuck,
                "noul": round(self.stuck_probability, 4),
            },
            "plan_progress": {
                "score": round(self.plan_progress_score, 4)
                if self.plan_progress_score is not None
                else None,
                "confidence": round(self.plan_progress_confidence, 4)
                if self.plan_progress_confidence is not None
                else None,
            },
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
            },
        }
        if self.need_system2_probability is not None:
            out["need_system2"] = {
                "needs_system2": self.needs_system2,
                "noul": round(self.need_system2_probability, 4),
            }
        if fallback_reason is not None:
            out["fallback_reason"] = fallback_reason
        return out


def parse_systemone_response(
    response: Mapping[str, Any],
    candidate_set: CandidateSet,
    *,
    stuck_threshold: float = 0.70,
    need_system2_threshold: float = 0.50,
    top_k: int = 3,
) -> SystemOneJudgment:
    """Strictly parse an official `/v1/systemone` `{model, answers, usage}` response."""
    if not isinstance(response, Mapping):
        raise ValueError("SystemOne response must be a JSON object")
    answers = response.get("answers")
    if not isinstance(answers, Mapping):
        raise ValueError("SystemOne response missing 'answers' object")

    action_map = candidate_set.action_map
    criteria_map = candidate_set.criteria

    next_ans = answers.get("next_action")
    if not isinstance(next_ans, Mapping):
        raise ValueError("SystemOne response missing 'answers.next_action'")
    if next_ans.get("type") not in (None, "choice"):
        raise ValueError(f"Expected choice answer for next_action, got {next_ans.get('type')!r}")

    raw_probs = next_ans.get("probabilities")
    probs: dict[str, float] = {}
    if raw_probs is not None:
        if not isinstance(raw_probs, Mapping):
            raise ValueError("next_action.probabilities must be an object")
        for k, v in raw_probs.items():
            if not _is_finite_prob(v):
                raise ValueError(f"Invalid probability for {k!r}: {v!r}")
            if k in action_map:
                probs[str(k)] = float(v)

    choice = next_ans.get("choice")
    if not isinstance(choice, str) or choice not in action_map:
        if probs:
            choice = max(sorted(probs.keys()), key=lambda k: probs[k])
        else:
            raise ValueError(f"Unknown or missing next_action choice: {choice!r}")

    raw_conf = next_ans.get("confidence")
    if raw_conf is not None:
        if not _is_finite_prob(raw_conf):
            raise ValueError(f"Invalid next_action confidence: {raw_conf!r}")
        confidence = float(raw_conf)
    elif choice in probs:
        confidence = probs[choice]
    else:
        raise ValueError("next_action missing both confidence and probabilities")

    if not probs:
        probs = {choice: confidence}

    all_ranked = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
    if len(all_ranked) >= 2:
        top1_top2_margin = max(0.0, float(all_ranked[0][1]) - float(all_ranked[1][1]))
    else:
        top1_top2_margin = confidence
    ranked = all_ranked[:top_k]
    top_candidates = [
        {
            "key": k,
            "probability": round(p, 4),
            "description": criteria_map[k],
            "action": dict(action_map[k]),
        }
        for k, p in ranked
    ]

    # Phase
    phase_choice: str | None = None
    phase_conf: float | None = None
    phase_ans = answers.get("phase")
    if isinstance(phase_ans, Mapping):
        if isinstance(phase_ans.get("choice"), str):
            phase_choice = phase_ans["choice"]
        if _is_finite_prob(phase_ans.get("confidence")):
            phase_conf = float(phase_ans["confidence"])

    # Stuck / looping (`type: "noul"` official; also tolerates choice/bool representations)
    stuck_prob = 0.0
    is_stuck = False
    stuck_ans = answers.get("stuck_or_looping")
    if isinstance(stuck_ans, Mapping):
        stype = stuck_ans.get("type")
        if stype == "noul" or "noul" in stuck_ans:
            val = stuck_ans.get("noul")
            if not _is_finite_prob(val):
                raise ValueError(f"Invalid stuck_or_looping noul probability: {val!r}")
            stuck_prob = float(val)
            is_stuck = stuck_prob >= stuck_threshold
        elif stype == "choice" and isinstance(stuck_ans.get("choice"), str):
            ch = stuck_ans["choice"].lower()
            sprobs = stuck_ans.get("probabilities") or {}
            if isinstance(sprobs, Mapping) and _is_finite_prob(sprobs.get("true")):
                stuck_prob = float(sprobs["true"])
                is_stuck = stuck_prob >= stuck_threshold
            else:
                is_stuck = ch == "true"
                stuck_prob = 1.0 if is_stuck else 0.0

    # Need System 2 (`type: "noul"` official; optional question)
    need_s2_prob: float | None = None
    needs_system2 = False
    need_s2_ans = answers.get("need_system2")
    if isinstance(need_s2_ans, Mapping):
        ntype = need_s2_ans.get("type")
        if ntype == "noul" or "noul" in need_s2_ans:
            val = need_s2_ans.get("noul")
            if not _is_finite_prob(val):
                raise ValueError(f"Invalid need_system2 noul probability: {val!r}")
            need_s2_prob = float(val)
            needs_system2 = need_s2_prob >= need_system2_threshold
        elif ntype == "choice" and isinstance(need_s2_ans.get("choice"), str):
            ch = need_s2_ans["choice"].lower()
            nprobs = need_s2_ans.get("probabilities") or {}
            pos_val: float | None = None
            if isinstance(nprobs, Mapping):
                if _is_finite_prob(nprobs.get("true")):
                    pos_val = float(nprobs["true"])
                elif _is_finite_prob(nprobs.get("yes")):
                    pos_val = float(nprobs["yes"])
            if pos_val is not None:
                need_s2_prob = pos_val
                needs_system2 = need_s2_prob >= need_system2_threshold
            else:
                needs_system2 = ch in {"true", "yes"}
                need_s2_prob = 1.0 if needs_system2 else 0.0

    # Plan progress (`type: "score"` official)
    progress_score: float | None = None
    progress_conf: float | None = None
    prog_ans = answers.get("plan_progress")
    if isinstance(prog_ans, Mapping):
        raw_score = prog_ans.get("score")
        if type(raw_score) in (int, float) and math.isfinite(float(raw_score)):
            progress_score = float(raw_score)
        if _is_finite_prob(prog_ans.get("confidence")):
            progress_conf = float(prog_ans["confidence"])

    usage = response.get("usage")
    in_tok = 0
    out_tok = 0
    if isinstance(usage, Mapping):
        raw_in = usage.get("input_tokens", usage.get("prompt_tokens", 0))
        raw_out = usage.get("output_tokens", usage.get("completion_tokens", 0))
        if type(raw_in) is not int or raw_in < 0:
            raise ValueError(f"Invalid usage.input_tokens: {raw_in!r}")
        if type(raw_out) is not int or raw_out < 0:
            raise ValueError(f"Invalid usage.output_tokens: {raw_out!r}")
        in_tok = raw_in
        out_tok = raw_out

    model_name = response.get("model")
    if not isinstance(model_name, str) or not model_name:
        model_name = "unknown"

    return SystemOneJudgment(
        model=model_name,
        selected_key=choice,
        selected_action=dict(action_map[choice]),
        confidence=confidence,
        top_candidates=top_candidates,
        phase=phase_choice,
        phase_confidence=phase_conf,
        is_stuck=is_stuck,
        stuck_probability=stuck_prob,
        plan_progress_score=progress_score,
        plan_progress_confidence=progress_conf,
        input_tokens=in_tok,
        output_tokens=out_tok,
        top1_top2_margin=top1_top2_margin,
        need_system2_probability=need_s2_prob,
        needs_system2=needs_system2,
    )


class InvalidPolicyOutput(ValueError):
    """The model exhausted its bounded attempts without a usable action."""


class OpenAIChatPolicy:
    """OpenAI-compatible `/v1/chat/completions` policy (e.g., Qwen4) using pluggable Formatter/Memory/ActionInterface."""

    def __init__(
        self,
        config: Clef2PolicyConfig | None = None,
        *,
        candidate_generator: CandidateActionGenerator | None = None,
        formatter: ObservationFormatter | None = None,
        action_interface: ActionInterface | None = None,
    ) -> None:
        self.config = config or Clef2PolicyConfig()
        self.candidate_generator = candidate_generator or CandidateActionGenerator(
            max_candidates=self.config.max_candidates,
            use_ai_coords=self.config.use_ai_coords,
        )
        self.formatter: ObservationFormatter = formatter or CompactJsonFormatter()
        self.action_interface: ActionInterface = action_interface or DefaultActionInterface()
        self.name = f"openai_chat:{self.config.model}"
        self.last_raw_response: str | None = None
        self.last_reasoning_content: str | None = None
        self.last_error_reason: str | None = None
        self.last_prompt_text: str | None = None
        self.last_decision_meta: dict[str, Any] | None = None
        self.last_candidates: CandidateSet | None = None
        self.last_workspace_tool_trace: list[dict[str, Any]] = []
        self.last_python_runs: list[dict[str, Any]] = []
        self.invalid_outputs = 0
        self.chat_calls = 0
        self.systemone_calls = 0
        self.system1_accepts = 0
        self.system2_fallbacks = 0
        self.stuck_detections = 0
        self.systemone_input_tokens = 0
        self.systemone_output_tokens = 0
        self.chat_input_tokens = 0
        self.chat_output_tokens = 0
        self.workspace_tool_calls = 0
        self.python_runs_count = 0
        self.systemone_latency_seconds = 0.0
        self.chat_latency_seconds = 0.0

    def _http_post_json(
        self,
        base_url: str,
        api_key: str,
        path: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        url = base_url.rstrip("/") + "/" + path.lstrip("/")
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        headers.update(self.config.extra_headers)
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
            body = resp.read().decode("utf-8")
        return json.loads(body)

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._http_post_json(self.config.base_url, self.config.api_key, path, payload)

    def _post_systemone_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        s1_url = self.config.systemone_base_url
        s1_key = self.config.systemone_api_key
        if (s1_url is None or s1_url == self.config.base_url) and (
            s1_key is None or s1_key == self.config.api_key
        ):
            # Preserve direct `_post_json` call path for single-endpoint servers and monkeypatches.
            return self._post_json(path, payload)
        return self._http_post_json(
            s1_url or self.config.base_url,
            s1_key if s1_key is not None else self.config.api_key,
            path,
            payload,
        )

    def _ensure_memory(
        self,
        state: dict[str, Any],
        history: list[dict[str, Any]],
        memory: MemoryHarness | None,
    ) -> MemoryHarness:
        if memory is not None:
            return memory
        tmp = SlidingWindowMemory()
        tmp.reset(state, goal=self.config.goal)
        for h in history[-tmp.window_size :]:
            tmp._history.append(h)
        return tmp

    @staticmethod
    def _extract_recent_failed_places(
        state: Mapping[str, Any],
        history: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[tuple[str, float, float]], str | None]:
        """Extract recently failed `cannot_place_entity` actions/coords and concise collision feedback."""
        excluded_actions: list[dict[str, Any]] = []
        blocked_coords: list[tuple[str, float, float]] = []
        seen_coords: set[tuple[str, float, float]] = set()
        feedback: str | None = None

        def _add_coord(item: Any, pos: Any) -> None:
            if not item or not isinstance(pos, Mapping) or "x" not in pos or "y" not in pos:
                return
            try:
                key = (str(item), round(float(pos["x"]), 1), round(float(pos["y"]), 1))
            except (TypeError, ValueError):
                return
            if key not in seen_coords:
                seen_coords.add(key)
                blocked_coords.append(key)

        if history:
            for rec in list(history)[-4:]:
                act = rec.get("action") or {}
                res = rec.get("action_result") or {}
                if act.get("cmd") == "clear_obstacles" and res.get("ok") is True:
                    # Obstacles were genuinely cleared -> allow retrying previously blocked placements
                    excluded_actions.clear()
                    blocked_coords.clear()
                    seen_coords.clear()
                    continue
                if (
                    act.get("cmd") == "place_entity"
                    and res.get("ok") is False
                    and res.get("reason") == "cannot_place_entity"
                ):
                    excluded_actions.append(dict(act))
                    _add_coord(act.get("item"), {"x": act.get("x"), "y": act.get("y")})
                    details = res.get("details") if isinstance(res.get("details"), Mapping) else {}
                    _add_coord(details.get("entity") or act.get("item"), details.get("position"))

        lar = state.get("last_action_result")
        if (
            isinstance(lar, Mapping)
            and lar.get("action_type") == "place_entity"
            and lar.get("ok") is False
            and lar.get("reason") == "cannot_place_entity"
        ):
            details = lar.get("details") if isinstance(lar.get("details"), Mapping) else {}
            ent = details.get("entity") or "entity"
            pos = details.get("position") if isinstance(details.get("position"), Mapping) else {}
            _add_coord(ent, pos)
            px = pos.get("x", "?")
            py = pos.get("y", "?")
            pdir = details.get("direction") or "?"
            blockers = details.get("blocking_entities")
            obstacles = details.get("blocking_obstacles")
            tile = details.get("tile")
            extra_parts: list[str] = []
            if isinstance(blockers, list) and blockers:
                extra_parts.append(f"blockers={','.join(str(b) for b in blockers)}")
            if tile:
                extra_parts.append(f"tile={tile}")
            extra = f" ({'; '.join(extra_parts)})" if extra_parts else ""
            has_obs = bool(isinstance(obstacles, list) and obstacles) or bool(
                isinstance(blockers, list)
                and any(
                    str(b).lower().startswith(("tree-", "dead-", "dry-", "big-rock", "huge-rock", "big-sand-rock"))
                    for b in blockers
                )
            )
            if has_obs:
                feedback = (
                    f"PLACEMENT_COLLISION_FEEDBACK: Previous place_entity {ent} at ({px}, {py}) "
                    f"dir={pdir} failed with cannot_place_entity{extra}. "
                    f"Natural obstacles (trees/rocks) block this site! Select a clear_obstacles candidate "
                    f"around ({px}, {py}) to chop/mine them first, then place {ent} cleanly."
                )
            else:
                feedback = (
                    f"PLACEMENT_COLLISION_FEEDBACK: Previous place_entity {ent} at ({px}, {py}) "
                    f"dir={pdir} failed with cannot_place_entity{extra}. "
                    f"Do NOT retry the exact same blocked coordinate; choose a different candidate, "
                    f"step aside, or compute a non-colliding coordinate with run_python."
                )

        return excluded_actions, blocked_coords, feedback

    def _generate_candidates(
        self,
        state: Mapping[str, Any],
        memory: MemoryHarness,
        *,
        history: Sequence[Mapping[str, Any]] | None = None,
    ) -> CandidateSet:
        known_entities = (
            memory.get_known_entities() if hasattr(memory, "get_known_entities") else ()
        )
        known_resources = (
            memory.get_known_resources() if hasattr(memory, "get_known_resources") else ()
        )
        ai_coords = memory.get_ai_coords() if hasattr(memory, "get_ai_coords") else None
        use_ai = bool(self.config.use_ai_coords or self.candidate_generator.use_ai_coords)
        excluded_places, blocked_coords, _ = self._extract_recent_failed_places(state, history)
        return self.candidate_generator.generate(
            state,
            goal=self._goal(memory),
            plan=memory.get_plan_notes(),
            excluded_actions=excluded_places,
            blocked_place_coords=blocked_coords,
            known_entities=known_entities,
            known_resources=known_resources,
            ai_coords=ai_coords if use_ai else None,
            use_ai_coords=use_ai,
        )

    def _build_chat_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Build a `shelf`-compliant `/v1/chat/completions` payload.

        Never emits hard `reasoning_budget_tokens`; instead forwards `presence_penalty`,
        `reasoning_close_mode` (`"soft"`/`"hard"`), `reserve_answer_tokens`,
        `answer_reserve_tokens`, and optional `post_thinking` sampling overrides.
        """
        payload: dict[str, Any] = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "messages": messages,
        }
        if self.config.enable_thinking is not None:
            payload["chat_template_kwargs"] = {
                "enable_thinking": bool(self.config.enable_thinking)
            }
        if self.config.presence_penalty is not None:
            payload["presence_penalty"] = float(self.config.presence_penalty)
        if self.config.reasoning_close_mode is not None:
            payload["reasoning_close_mode"] = self.config.reasoning_close_mode
        if self.config.reserve_answer_tokens is not None:
            payload["reserve_answer_tokens"] = bool(self.config.reserve_answer_tokens)
        if self.config.answer_reserve_tokens is not None:
            payload["answer_reserve_tokens"] = int(self.config.answer_reserve_tokens)
        if self.config.post_thinking is not None and self.config.enable_thinking is not False:
            payload["post_thinking"] = dict(self.config.post_thinking)
        return payload

    def _invoke_chat(
        self,
        user_content: str,
        memory: MemoryHarness,
        *,
        candidate_set: CandidateSet | None = None,
        step_idx: int | None = None,
        tick: int | None = None,
    ) -> dict[str, Any]:
        constrained = candidate_set is not None
        workspace: AIWorkspace | None = getattr(memory, "workspace", None)
        ws_tools_active = (
            workspace is not None
            and (self.config.enable_workspace_tools or isinstance(memory, AIWorkspaceMemory))
            and self.config.max_tool_turns > 0
        )
        if workspace is not None:
            workspace.begin_step()

        if constrained:
            assert candidate_set is not None
            k_max = len(candidate_set) - 1
            system_prompt = CANDIDATE_CONSTRAINED_SYSTEM_PROMPT
            full_user_content = (
                f"{user_content}\n"
                f"LEGAL CANDIDATE ACTIONS [0..{k_max}]:\n"
                f"{candidate_set.format_numbered_list()}\n"
                f"Choose candidate_index in [0, {k_max}] and reply with ONLY "
                f'{{"candidate_index": <int>, "plan_note": "<concise next subgoal>"}}.'
            )
            retry_prompt = (
                f"Reply with ONLY one valid JSON object "
                f'{{"candidate_index": <int in 0..{k_max}>, "plan_note": "<concise next subgoal>"}}.'
            )
        else:
            system_prompt = self.action_interface.system_prompt
            full_user_content = user_content
            retry_prompt = "Reply with one complete JSON action matching the schema."

        if ws_tools_active:
            system_prompt = f"{system_prompt}\n{WORKSPACE_TOOLS_PROMPT_ADDENDUM}"

        self.last_prompt_text = full_user_content
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": full_user_content},
        ]
        chat_payload = self._build_chat_payload(messages)
        self.last_raw_response = None
        self.last_reasoning_content = None
        self.last_error_reason = None
        self.last_workspace_tool_trace = []
        self.last_python_runs = []
        step_chat_lat = 0.0
        step_chat_in = 0
        step_chat_out = 0
        parse_errors: list[str] = []
        reasoning_chunks: list[str] = []
        selected_idx: int | None = None
        selected_key: str | None = None
        tool_turns_used = 0
        parse_attempts = 0

        while True:
            self.chat_calls += 1
            t0 = time.monotonic()
            try:
                resp = self._post_json(self.config.chat_path, chat_payload)
                dt = time.monotonic() - t0
                self.chat_latency_seconds += dt
                step_chat_lat += dt
                usage = resp.get("usage") if isinstance(resp, Mapping) else None
                if isinstance(usage, Mapping):
                    in_t = usage.get("prompt_tokens", usage.get("input_tokens"))
                    out_t = usage.get("completion_tokens", usage.get("output_tokens"))
                    if type(in_t) is int and in_t >= 0:
                        self.chat_input_tokens += in_t
                        step_chat_in += in_t
                    if type(out_t) is int and out_t >= 0:
                        self.chat_output_tokens += out_t
                        step_chat_out += out_t
                msg = resp["choices"][0]["message"]
                reasoning = msg.get("reasoning_content")
                if isinstance(reasoning, str) and reasoning:
                    reasoning_chunks.append(reasoning)
                    self.last_reasoning_content = "\n---\n".join(reasoning_chunks)
                raw_tool_calls = msg.get("tool_calls")
                content = msg.get("content")
                if content is None and raw_tool_calls:
                    content = ""
                if not isinstance(content, str):
                    raise ValueError("Missing chat content")
                self.last_raw_response = content

                # Check for workspace tool invocation (up to `max_tool_turns` per step).
                if ws_tools_active and workspace is not None:
                    tool_req = parse_workspace_tool_call(
                        content,
                        openai_tool_calls=raw_tool_calls if isinstance(raw_tool_calls, list) else None,
                    )
                    if tool_req is not None:
                        tname, targs = tool_req
                        if tool_turns_used < self.config.max_tool_turns:
                            tool_turns_used += 1
                            self.workspace_tool_calls += 1
                            if tname == "run_python":
                                self.python_runs_count += 1
                            tool_res = workspace.execute_tool(
                                tname, targs, step_idx=step_idx, tick=tick
                            )
                            self.last_workspace_tool_trace = workspace.get_step_tool_trace()
                            self.last_python_runs = workspace.get_step_python_runs()
                            messages.append(
                                {
                                    "role": "assistant",
                                    "content": content or json.dumps({"tool": tname, "args": targs}, ensure_ascii=False),
                                }
                            )
                            remaining_turns = self.config.max_tool_turns - tool_turns_used
                            res_json = json.dumps(tool_res, ensure_ascii=False, separators=(",", ":"))
                            if remaining_turns > 0:
                                followup = (
                                    f"TOOL_RESULT ({tname}): {res_json}\n"
                                    f"You have {remaining_turns} workspace tool turn(s) remaining, "
                                    f"or reply now with your final game action JSON."
                                )
                            else:
                                followup = (
                                    f"TOOL_RESULT ({tname}): {res_json}\n"
                                    f"Workspace tool budget reached. {retry_prompt}"
                                )
                            messages.append({"role": "user", "content": followup})
                            continue
                        else:
                            raise ValueError(
                                f"Workspace tool budget ({self.config.max_tool_turns}) exhausted; "
                                f"expected final action JSON instead of tool {tname!r}"
                            )

                if not content.strip() and self.last_reasoning_content:
                    raise ValueError(
                        "Empty chat content (reasoning_content truncated before JSON answer)"
                    )
                if constrained:
                    assert candidate_set is not None
                    selected_idx, raw_action, plan_note = parse_candidate_selection_response(
                        content, candidate_set
                    )
                    selected_key = candidate_set.candidates[selected_idx].key
                    action = self.action_interface.validate_action(raw_action)
                else:
                    action, plan_note = self.action_interface.parse_response(content)
            except (ValueError, TypeError, KeyError, IndexError, RecursionError) as exc:
                self.invalid_outputs += 1
                err_msg = f"attempt_{parse_attempts}: {type(exc).__name__}: {exc}"
                parse_errors.append(err_msg)
                self.last_error_reason = "; ".join(parse_errors)
                if parse_attempts >= self.config.parse_retries:
                    raise InvalidPolicyOutput(
                        f"Invalid chat action after retries ({self.last_error_reason})"
                    ) from exc
                parse_attempts += 1
                messages.append({"role": "user", "content": retry_prompt})
                continue

            if plan_note:
                memory.add_plan_note(plan_note)
            meta: dict[str, Any] = {
                "decision_source": "chat_constrained" if constrained else "chat",
                "candidate_constrained": constrained,
                "chat_latency_ms": round(step_chat_lat * 1000.0, 3),
                "chat_input_tokens": step_chat_in,
                "chat_output_tokens": step_chat_out,
                "parse_retries_used": parse_attempts,
                "has_reasoning": bool(self.last_reasoning_content),
            }
            if workspace is not None:
                self.last_workspace_tool_trace = workspace.get_step_tool_trace()
                self.last_python_runs = workspace.get_step_python_runs()
                if self.last_workspace_tool_trace:
                    meta["workspace_tool_turns"] = tool_turns_used
                    meta["workspace_tool_trace"] = list(self.last_workspace_tool_trace)
                if self.last_python_runs:
                    meta["python_runs"] = list(self.last_python_runs)
            if constrained:
                assert candidate_set is not None
                meta["selected_candidate_index"] = selected_idx
                meta["selected_key"] = selected_key
                meta["candidate_count"] = len(candidate_set)
                if selected_idx is not None and action != candidate_set.candidates[selected_idx].action:
                    meta["custom_place_override"] = True
            if plan_note:
                meta["plan_note"] = plan_note
            if parse_errors:
                meta["recovered_parse_errors"] = parse_errors
            self.last_decision_meta = meta
            return action

    def _goal(self, memory: MemoryHarness) -> str:
        return memory.render_for_prompt().get("goal") or self.config.goal

    def select_action(
        self,
        state: dict[str, Any],
        step_idx: int,
        history: list[dict[str, Any]],
        *,
        memory: MemoryHarness | None = None,
        formatter: ObservationFormatter | None = None,
    ) -> dict[str, Any] | None:
        mem = self._ensure_memory(state, history, memory)
        fmt = formatter or self.formatter
        user_content = fmt.format_prompt_text(
            state, mem, goal=self._goal(mem), step_idx=step_idx
        )
        _, _, collision_feedback = self._extract_recent_failed_places(state, history)
        if collision_feedback:
            user_content = f"{user_content}\n{collision_feedback}"
        tick = state.get("tick")
        if self.config.candidate_constrained:
            candidate_set = self._generate_candidates(state, mem, history=history)
            self.last_candidates = candidate_set
            return self._invoke_chat(
                user_content, mem, candidate_set=candidate_set, step_idx=step_idx, tick=tick
            )
        self.last_candidates = None
        return self._invoke_chat(user_content, mem, step_idx=step_idx, tick=tick)


class Clef2SystemOnePolicy(OpenAIChatPolicy):
    """Official Cloudflare/clef-2 `/v1/systemone` policy supporting pure System 1 & Hybrid System 1/2.

    - Builds official `{model, state: {a_static, b_dynamic}, questions}` requests with deterministic
      `CandidateActionGenerator` choices (`next_action`), `phase`, `stuck_or_looping` (`noul`),
      and `plan_progress` (`score`).
    - Pure System 1 mode (`systemone_mode="system1"`): adopts `answers["next_action"]` directly
      (0 output tokens, zero chat calls).
    - Hybrid mode (`systemone_mode="hybrid"`): fast-accepts System 1 when
      `confidence >= confidence_threshold` and `not is_stuck`; otherwise injects `SYSTEMONE_JUDGMENT`
      and falls back to System 2 (`/v1/chat/completions`).
    """

    def __init__(
        self,
        config: Clef2PolicyConfig | None = None,
        *,
        candidate_generator: CandidateActionGenerator | None = None,
        formatter: ObservationFormatter | None = None,
        action_interface: ActionInterface | None = None,
    ) -> None:
        if config is None:
            config = Clef2PolicyConfig(use_systemone=True, strict_systemone_response=True)
        super().__init__(
            config=config,
            candidate_generator=candidate_generator,
            formatter=formatter,
            action_interface=action_interface,
        )
        self.name = f"clef2_systemone:{self.config.systemone_mode}:{self.systemone_model}"
        self.last_systemone_request: dict[str, Any] | None = None
        self.last_systemone_response: dict[str, Any] | None = None
        self.last_systemone_judgment: dict[str, Any] | None = None
        self._last_s1_latency_ms: float = 0.0
        self._last_s1_in_tokens: int = 0
        self._last_s1_out_tokens: int = 0
        self._enforce_strict_default = True

    @property
    def systemone_model(self) -> str:
        return self.config.systemone_model or self.config.model

    def _should_use_systemone(self) -> bool:
        return True

    def _is_strict_systemone(self) -> bool:
        return self._enforce_strict_default or self.config.strict_systemone_response

    def build_systemone_payload(
        self,
        state: dict[str, Any],
        step_idx: int,
        memory: MemoryHarness,
        formatter: ObservationFormatter,
        *,
        history: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], CandidateSet]:
        goal = self._goal(memory)
        structured = formatter.format_payload(state, memory, goal=goal, step_idx=step_idx)
        obs_digest = structured.get("observation")
        if not isinstance(obs_digest, Mapping):
            obs_digest = compact_state_for_prompt(state)
        mem_view = structured.get("memory")
        if not isinstance(mem_view, Mapping):
            mem_view = memory.render_for_prompt()

        candidate_set = self._generate_candidates(state, memory, history=history)
        req = build_systemone_request(
            model=self.systemone_model,
            goal=goal,
            step_idx=step_idx,
            observation_digest=obs_digest,
            memory_view=mem_view,
            candidate_set=candidate_set,
            static_rules=self.config.static_rules,
            local_grid=structured.get("local_grid") if isinstance(structured.get("local_grid"), str) else None,
            enable_need_system2=self.config.enable_need_system2,
        )
        return req, candidate_set

    def query_systemone(
        self,
        request_payload: dict[str, Any],
    ) -> dict[str, Any]:
        """POST an official `{model, state, questions}` payload to `/v1/systemone`."""
        payload = request_payload
        if "questions" not in payload or "state" not in payload:
            # Wrap legacy formatted payloads into official schema if invoked directly.
            cand_set = self.candidate_generator.generate(
                payload.get("observation") or {},
                goal=str(payload.get("goal") or self.config.goal),
            )
            payload = build_systemone_request(
                model=self.systemone_model,
                goal=str(payload.get("goal") or self.config.goal),
                step_idx=int(payload.get("step", 0)),
                observation_digest=payload.get("observation") or {},
                memory_view=payload.get("memory") or {},
                candidate_set=cand_set,
                static_rules=self.config.static_rules,
                local_grid=payload.get("local_grid") if isinstance(payload.get("local_grid"), str) else None,
                enable_need_system2=self.config.enable_need_system2,
            )

        validate_systemone_request(payload)
        self.last_systemone_request = payload
        self.systemone_calls += 1
        t0 = time.monotonic()
        res = self._post_systemone_json(self.config.systemone_path, payload)
        dt = time.monotonic() - t0
        self.systemone_latency_seconds += dt
        self._last_s1_latency_ms = round(dt * 1000.0, 3)
        self._last_s1_in_tokens = 0
        self._last_s1_out_tokens = 0
        if not isinstance(res, dict):
            raise ValueError("Invalid systemone response")
        json.dumps(res, ensure_ascii=False, allow_nan=False).encode("utf-8")
        usage = res.get("usage")
        if isinstance(usage, Mapping):
            in_t = usage.get("input_tokens", usage.get("prompt_tokens"))
            out_t = usage.get("output_tokens", usage.get("completion_tokens"))
            if type(in_t) is int and in_t >= 0:
                self.systemone_input_tokens += in_t
                self._last_s1_in_tokens = in_t
            if type(out_t) is int and out_t >= 0:
                self.systemone_output_tokens += out_t
                self._last_s1_out_tokens = out_t
        self.last_systemone_response = res
        return res

    def _build_escalation_gate(
        self,
        judgment: SystemOneJudgment,
        *,
        escalated: bool,
        reason: str | None,
    ) -> dict[str, Any]:
        return {
            "confidence": round(judgment.confidence, 4),
            "confidence_threshold": self.config.confidence_threshold,
            "top1_top2_margin": round(judgment.top1_top2_margin, 4),
            "confidence_margin_threshold": self.config.confidence_margin_threshold,
            "enable_need_system2": bool(self.config.enable_need_system2),
            "need_system2_prob": round(judgment.need_system2_probability, 4)
            if judgment.need_system2_probability is not None
            else None,
            "need_system2_threshold": self.config.need_system2_threshold,
            "needs_system2": bool(self.config.enable_need_system2 and judgment.needs_system2),
            "stuck_prob": round(judgment.stuck_probability, 4),
            "stuck_threshold": self.config.stuck_threshold,
            "is_stuck": judgment.is_stuck,
            "escalated": escalated,
            "reason": reason,
        }

    def _select_pure_system1(
        self,
        req_payload: dict[str, Any],
        candidate_set: CandidateSet,
    ) -> dict[str, Any]:
        for attempt in range(self.config.parse_retries + 1):
            try:
                res = self.query_systemone(req_payload)
                judgment = parse_systemone_response(
                    res,
                    candidate_set,
                    stuck_threshold=self.config.stuck_threshold,
                    need_system2_threshold=self.config.need_system2_threshold,
                )
                action = self.action_interface.validate_action(judgment.selected_action)
            except (ValueError, TypeError, KeyError, OSError, RecursionError) as exc:
                self.invalid_outputs += 1
                self.last_error_reason = f"system1_attempt_{attempt}: {type(exc).__name__}: {exc}"
                if attempt >= self.config.parse_retries:
                    raise InvalidPolicyOutput(
                        f"Invalid SystemOne response in system1 mode ({self.last_error_reason})"
                    ) from exc
                continue
            if judgment.is_stuck:
                self.stuck_detections += 1
            self.system1_accepts += 1
            jdict = judgment.to_dict(decision_source="system1")
            self.last_systemone_judgment = jdict
            self.last_decision_meta = {
                "decision_source": "system1",
                "selected_key": judgment.selected_key,
                "confidence": round(judgment.confidence, 4),
                "top1_top2_margin": round(judgment.top1_top2_margin, 4),
                "phase": judgment.phase,
                "stuck_or_looping": judgment.is_stuck,
                "stuck_prob": round(judgment.stuck_probability, 4),
                "plan_progress": round(judgment.plan_progress_score, 4)
                if judgment.plan_progress_score is not None
                else None,
                "candidate_count": len(candidate_set),
                "s1_latency_ms": self._last_s1_latency_ms,
                "s1_input_tokens": self._last_s1_in_tokens,
                "s1_output_tokens": self._last_s1_out_tokens,
                "escalation_gate": self._build_escalation_gate(
                    judgment, escalated=False, reason=None
                ),
            }
            return action
        raise AssertionError("unreachable")

    def select_action(
        self,
        state: dict[str, Any],
        step_idx: int,
        history: list[dict[str, Any]],
        *,
        memory: MemoryHarness | None = None,
        formatter: ObservationFormatter | None = None,
    ) -> dict[str, Any] | None:
        mem = self._ensure_memory(state, history, memory)
        fmt = formatter or self.formatter

        self.last_systemone_request = None
        self.last_systemone_response = None
        self.last_systemone_judgment = None
        self.last_candidates = None
        self.last_prompt_text = None
        self.last_raw_response = None
        self.last_reasoning_content = None
        self.last_error_reason = None
        self.last_decision_meta = None
        self.last_workspace_tool_trace = []
        self.last_python_runs = []
        self._last_s1_latency_ms = 0.0
        self._last_s1_in_tokens = 0
        self._last_s1_out_tokens = 0

        systemone_hint: dict[str, Any] | None = None
        fallback_reason: str | None = None
        escalation_gate: dict[str, Any] | None = None
        if self._should_use_systemone():
            req_payload, candidate_set = self.build_systemone_payload(
                state, step_idx, mem, fmt, history=history
            )
            self.last_candidates = candidate_set

            if self.config.systemone_mode == "system1":
                return self._select_pure_system1(req_payload, candidate_set)

            # Hybrid mode: System 1 confidence/margin/stuck gate -> optional System 2 chat fallback
            raw_res: dict[str, Any] | None = None
            try:
                raw_res = self.query_systemone(req_payload)
            except (ValueError, OSError, RecursionError) as exc:
                self.invalid_outputs += 1
                self.last_error_reason = f"systemone_request_error: {type(exc).__name__}: {exc}"
                fallback_reason = "systemone_request_error"

            if raw_res is not None:
                if "answers" in raw_res:
                    try:
                        judgment = parse_systemone_response(
                            raw_res,
                            candidate_set,
                            stuck_threshold=self.config.stuck_threshold,
                            need_system2_threshold=self.config.need_system2_threshold,
                        )
                    except (ValueError, TypeError, KeyError) as exc:
                        self.invalid_outputs += 1
                        self.last_error_reason = f"systemone_parse_error: {type(exc).__name__}: {exc}"
                        fallback_reason = "systemone_parse_error"
                    else:
                        if judgment.is_stuck:
                            self.stuck_detections += 1
                        confident = (
                            self.config.confidence_threshold <= 0.0
                            or judgment.confidence >= self.config.confidence_threshold
                        )
                        margin_ok = (
                            self.config.confidence_margin_threshold <= 0.0
                            or judgment.top1_top2_margin >= self.config.confidence_margin_threshold
                        )
                        need_s2_triggered = bool(
                            self.config.enable_need_system2 and judgment.needs_system2
                        )
                        if confident and margin_ok and not need_s2_triggered and not judgment.is_stuck:
                            try:
                                action = self.action_interface.validate_action(judgment.selected_action)
                            except (ValueError, TypeError) as exc:
                                self.invalid_outputs += 1
                                self.last_error_reason = (
                                    f"systemone_invalid_candidate: {type(exc).__name__}: {exc}"
                                )
                                fallback_reason = "systemone_invalid_candidate"
                                escalation_gate = self._build_escalation_gate(
                                    judgment, escalated=True, reason=fallback_reason
                                )
                            else:
                                self.system1_accepts += 1
                                jdict = judgment.to_dict(decision_source="system1")
                                self.last_systemone_judgment = jdict
                                s1_meta: dict[str, Any] = {
                                    "decision_source": "system1",
                                    "selected_key": judgment.selected_key,
                                    "confidence": round(judgment.confidence, 4),
                                    "top1_top2_margin": round(judgment.top1_top2_margin, 4),
                                    "phase": judgment.phase,
                                    "stuck_or_looping": judgment.is_stuck,
                                    "stuck_prob": round(judgment.stuck_probability, 4),
                                    "plan_progress": round(judgment.plan_progress_score, 4)
                                    if judgment.plan_progress_score is not None
                                    else None,
                                    "candidate_count": len(candidate_set),
                                    "s1_latency_ms": self._last_s1_latency_ms,
                                    "s1_input_tokens": self._last_s1_in_tokens,
                                    "s1_output_tokens": self._last_s1_out_tokens,
                                    "escalation_gate": self._build_escalation_gate(
                                        judgment, escalated=False, reason=None
                                    ),
                                }
                                if judgment.need_system2_probability is not None:
                                    s1_meta["needs_system2"] = need_s2_triggered
                                    s1_meta["need_system2_prob"] = round(
                                        judgment.need_system2_probability, 4
                                    )
                                self.last_decision_meta = s1_meta
                                return action
                        else:
                            reasons: list[str] = []
                            if not confident:
                                reasons.append("low_confidence")
                            if not margin_ok:
                                reasons.append("low_margin")
                            if need_s2_triggered:
                                reasons.append("need_system2")
                            if judgment.is_stuck:
                                reasons.append("stuck")
                            if reasons == ["stuck"]:
                                fallback_reason = "stuck_or_looping"
                            else:
                                fallback_reason = "_and_".join(reasons)
                            escalation_gate = self._build_escalation_gate(
                                judgment, escalated=True, reason=fallback_reason
                            )
                            systemone_hint = judgment.to_dict(
                                decision_source="system2_fallback",
                                fallback_reason=fallback_reason,
                            )
                            self.last_systemone_judgment = systemone_hint
                elif not self._is_strict_systemone():
                    # Backwards-compatible handling for legacy mock responses without `answers`.
                    note = raw_res.get("plan_note")
                    if "action" in raw_res:
                        candidate = raw_res["action"]
                        try:
                            action = self.action_interface.validate_action(candidate)
                        except (ValueError, TypeError):
                            self.invalid_outputs += 1
                            systemone_hint = None
                        else:
                            note = candidate.get("plan_note") or note
                            if isinstance(note, str):
                                mem.add_plan_note(note)
                            self.system1_accepts += 1
                            self.last_decision_meta = {
                                "decision_source": "system1_legacy",
                                "s1_latency_ms": self._last_s1_latency_ms,
                            }
                            return action
                    else:
                        if isinstance(note, str):
                            mem.add_plan_note(note)
                        systemone_hint = raw_res
                        fallback_reason = "legacy_hint"
                else:
                    self.invalid_outputs += 1
                    fallback_reason = "invalid_systemone_schema"

            self.system2_fallbacks += 1

        user_content = fmt.format_prompt_text(
            state, mem, goal=self._goal(mem), step_idx=step_idx
        )
        _, _, collision_feedback = self._extract_recent_failed_places(state, history)
        if collision_feedback:
            user_content = f"{user_content}\n{collision_feedback}"
        if systemone_hint is not None:
            hint_json = json.dumps(systemone_hint, separators=(",", ":"), ensure_ascii=False)
            user_content = f"{user_content}\nSYSTEMONE_JUDGMENT:{hint_json}"
        s2_candidates: CandidateSet | None = None
        if self.config.candidate_constrained:
            s2_candidates = self.last_candidates or self._generate_candidates(
                state, mem, history=history
            )
            self.last_candidates = s2_candidates
        action = self._invoke_chat(
            user_content,
            mem,
            candidate_set=s2_candidates,
            step_idx=step_idx,
            tick=state.get("tick"),
        )
        if self._should_use_systemone():
            chat_meta = dict(self.last_decision_meta or {})
            meta: dict[str, Any] = {
                "decision_source": "system2_fallback",
                "fallback_reason": fallback_reason or "fallback",
                "candidate_constrained": bool(self.config.candidate_constrained),
                "candidate_count": len(self.last_candidates) if self.last_candidates is not None else 0,
                "s1_latency_ms": self._last_s1_latency_ms,
                "s1_input_tokens": self._last_s1_in_tokens,
                "s1_output_tokens": self._last_s1_out_tokens,
                "s2_latency_ms": chat_meta.get("chat_latency_ms"),
                "s2_input_tokens": chat_meta.get("chat_input_tokens"),
                "s2_output_tokens": chat_meta.get("chat_output_tokens"),
                "parse_retries_used": chat_meta.get("parse_retries_used", 0),
                "has_reasoning": chat_meta.get("has_reasoning", False),
            }
            if "workspace_tool_turns" in chat_meta:
                meta["workspace_tool_turns"] = chat_meta["workspace_tool_turns"]
            if "workspace_tool_trace" in chat_meta:
                meta["workspace_tool_trace"] = chat_meta["workspace_tool_trace"]
            if "python_runs" in chat_meta:
                meta["python_runs"] = chat_meta["python_runs"]
            if "selected_candidate_index" in chat_meta:
                meta["selected_candidate_index"] = chat_meta["selected_candidate_index"]
            if "selected_key" in chat_meta:
                meta["selected_key"] = chat_meta["selected_key"]
            if "custom_place_override" in chat_meta:
                meta["custom_place_override"] = chat_meta["custom_place_override"]
            if "plan_note" in chat_meta:
                meta["plan_note"] = chat_meta["plan_note"]
            if escalation_gate is not None:
                meta["escalation_gate"] = escalation_gate
            if isinstance(self.last_systemone_judgment, Mapping):
                na = self.last_systemone_judgment.get("next_action") or {}
                ph = self.last_systemone_judgment.get("phase") or {}
                st = self.last_systemone_judgment.get("stuck_or_looping") or {}
                ns2 = self.last_systemone_judgment.get("need_system2")
                meta.update(
                    {
                        "system1_top_choice": na.get("choice"),
                        "confidence": na.get("confidence"),
                        "top1_top2_margin": na.get("top1_top2_margin"),
                        "phase": ph.get("choice"),
                        "stuck_or_looping": st.get("is_stuck"),
                        "stuck_prob": st.get("noul"),
                    }
                )
                if isinstance(ns2, Mapping):
                    meta["needs_system2"] = ns2.get("needs_system2")
                    meta["need_system2_prob"] = ns2.get("noul")
            self.last_decision_meta = meta
        return action


class Clef2OpenAIPolicy(Clef2SystemOnePolicy):
    """Backwards-compatible Clef-2 policy upgraded to official `/v1/systemone` + `/v1/chat/completions`."""

    def __init__(
        self,
        config: Clef2PolicyConfig | None = None,
        *,
        candidate_generator: CandidateActionGenerator | None = None,
        formatter: ObservationFormatter | None = None,
        action_interface: ActionInterface | None = None,
    ) -> None:
        super().__init__(
            config=config or Clef2PolicyConfig(),
            candidate_generator=candidate_generator,
            formatter=formatter,
            action_interface=action_interface,
        )
        self.name = f"clef2_openai:{self.config.model}"
        self._enforce_strict_default = False

    def _should_use_systemone(self) -> bool:
        return bool(self.config.use_systemone)


# ---------------------------------------------------------------------------
# Episode Runner
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Deterministic Non-Cheating Progress Signature & Stall Tracker
# ---------------------------------------------------------------------------


def compute_progress_signature(
    state: Mapping[str, Any],
    *,
    milestones: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute a deterministic, non-cheating progress snapshot from a Factorio observation.

    Covers:
    - cumulative production stats (`produced`)
    - researched technologies & unlocked recipe count
    - placed entity counts, fueled/working counts, configured assembler recipes, connected drills/inserters
    - key inventory item holdings
    - active research & progress ratio
    - scenario delivery progress (for `base/supply`)
    - optional milestone set
    """
    produced_raw = (state.get("production_stats") or {}).get("produced") or {}
    produced = {
        str(k): int(v)
        for k, v in produced_raw.items()
        if isinstance(v, (int, float)) and int(v) > 0
    }

    researched_techs = sorted(
        str(t.get("name"))
        for t in (state.get("tech_tree") or [])
        if isinstance(t, Mapping) and t.get("researched") and t.get("name")
    )
    avail_recipes = state.get("available_recipes") or []
    unlocked_recipe_count = len(avail_recipes) if isinstance(avail_recipes, Sequence) else 0

    placed_counts: dict[str, int] = {}
    fueled_counts: dict[str, int] = {}
    working_counts: dict[str, int] = {}
    force_summary = state.get("force_entity_summary") or {}
    if isinstance(force_summary, Mapping) and force_summary:
        for ename, rec in force_summary.items():
            if not isinstance(rec, Mapping):
                continue
            key = str(ename)
            cnt = int(rec.get("count") or 0)
            fl = int(rec.get("fueled") or 0)
            wk = int(rec.get("working") or 0)
            if cnt > 0:
                placed_counts[key] = cnt
            if fl > 0:
                fueled_counts[key] = fl
            if wk > 0:
                working_counts[key] = wk

    nearby_entities = [e for e in (state.get("nearby_entities") or []) if isinstance(e, Mapping)]
    if not placed_counts and nearby_entities:
        for e in nearby_entities:
            ename = str(e.get("name") or "")
            if not ename or ename == "red-chest":
                continue
            placed_counts[ename] = placed_counts.get(ename, 0) + 1
            st_val = str(e.get("status") or "")
            invs = e.get("inventories") or {}
            has_fuel = (
                st_val == "working"
                or int(e.get("fuel_count") or 0) > 0
                or float(e.get("burner_fuel_j") or 0.0) > 0.0
                or sum(int(v) for v in (invs.get("fuel") or {}).values()) > 0
            )
            if has_fuel:
                fueled_counts[ename] = fueled_counts.get(ename, 0) + 1
            if st_val == "working":
                working_counts[ename] = working_counts.get(ename, 0) + 1

    assembler_recipes: list[str] = []
    connected_logistics = 0
    entity_inputs_by_type: dict[str, int] = {}
    for e in nearby_entities:
        etype = str(e.get("type") or "")
        ename = str(e.get("name") or "")
        if etype == "assembling-machine" and e.get("recipe"):
            assembler_recipes.append(str(e["recipe"]))
        if etype in ("mining-drill", "inserter") and (
            e.get("drop_target_unit_number") is not None
            or e.get("pickup_target_unit_number") is not None
        ):
            connected_logistics += 1
        invs = e.get("inventories") or {}
        if etype == "lab":
            packs = sum(int(v) for v in (invs.get("input") or {}).values())
            if packs > 0:
                entity_inputs_by_type["lab_packs"] = entity_inputs_by_type.get("lab_packs", 0) + packs
        elif etype == "assembling-machine":
            inp = sum(int(v) for v in (invs.get("input") or {}).values())
            if inp > 0:
                entity_inputs_by_type["assembler_input"] = entity_inputs_by_type.get("assembler_input", 0) + inp
        elif etype in ("container", "logistic-container") and ename != "red-chest":
            ch = sum(int(v) for v in (invs.get("chest") or {}).values())
            if ch > 0:
                entity_inputs_by_type["chest_items"] = entity_inputs_by_type.get("chest_items", 0) + ch

    inv_raw = (state.get("agent") or {}).get("inventory") or {}
    inventory = {
        str(k): int(v)
        for k, v in inv_raw.items()
        if isinstance(v, (int, float)) and int(v) > 0
    }

    research = state.get("research") or {}
    cur_res = str(research.get("current")) if research.get("current") else None
    res_prog = round(float(research.get("progress") or 0.0), 4)

    scenario = state.get("scenario_info") or {}
    delivered_raw = scenario.get("delivered") or {}
    scenario_delivered = {
        str(k): int(v)
        for k, v in delivered_raw.items()
        if isinstance(v, (int, float)) and int(v) > 0
    }
    scenario_level = int(scenario.get("level") or 0)

    return {
        "produced": produced,
        "produced_total": sum(produced.values()),
        "researched_techs": researched_techs,
        "unlocked_recipe_count": unlocked_recipe_count,
        "placed_counts": dict(sorted(placed_counts.items())),
        "fueled_counts": dict(sorted(fueled_counts.items())),
        "working_counts": dict(sorted(working_counts.items())),
        "assembler_recipes": sorted(set(assembler_recipes)),
        "connected_logistics": connected_logistics,
        "entity_inputs": dict(sorted(entity_inputs_by_type.items())),
        "inventory": dict(sorted(inventory.items())),
        "current_research": cur_res,
        "research_progress": res_prog,
        "scenario_level": scenario_level,
        "scenario_delivered": dict(sorted(scenario_delivered.items())),
        "milestones": sorted(set(str(m) for m in milestones)),
    }


class ProgressTracker:
    """Tracks monotonic high-water-mark progress to detect true no-progress stalls without oscillation resets."""

    def __init__(self, initial_state: Mapping[str, Any], *, initial_milestones: Sequence[str] = ()) -> None:
        sig = compute_progress_signature(initial_state, milestones=initial_milestones)
        self._hwm_produced: dict[str, int] = dict(sig["produced"])
        self._hwm_techs: set[str] = set(sig["researched_techs"])
        self._hwm_recipes: int = int(sig["unlocked_recipe_count"])
        self._hwm_placed: dict[str, int] = dict(sig["placed_counts"])
        self._hwm_fueled: dict[str, int] = dict(sig["fueled_counts"])
        self._hwm_working: dict[str, int] = dict(sig["working_counts"])
        self._hwm_asm_recipes: set[str] = set(sig["assembler_recipes"])
        self._hwm_connected: int = int(sig["connected_logistics"])
        self._hwm_entity_inputs: dict[str, int] = dict(sig["entity_inputs"])
        self._hwm_inventory: dict[str, int] = dict(sig["inventory"])
        self._hwm_research_started: set[str] = (
            {sig["current_research"]} if sig["current_research"] else set()
        )
        self._hwm_research_progress: dict[str, float] = (
            {sig["current_research"]: float(sig["research_progress"])}
            if sig["current_research"]
            else {}
        )
        self._hwm_scenario_level: int = int(sig["scenario_level"])
        self._hwm_scenario_delivered: dict[str, int] = dict(sig["scenario_delivered"])
        self._hwm_milestones: set[str] = set(sig["milestones"])

        self.no_progress_streak: int = 0
        self.max_no_progress_streak: int = 0
        self.progress_steps: int = 0

    @staticmethod
    def _advance_int_map(hwm: dict[str, int], cur: Mapping[str, int]) -> bool:
        progressed = False
        for k, v in cur.items():
            iv = int(v)
            if iv > hwm.get(k, 0):
                hwm[k] = iv
                progressed = True
        return progressed

    def update(
        self,
        state: Mapping[str, Any],
        *,
        milestones: Sequence[str] = (),
    ) -> tuple[bool, int, dict[str, Any]]:
        """Compare `state` against monotonic high-water marks; return `(made_progress, streak, compact_summary)`."""
        sig = compute_progress_signature(state, milestones=milestones)
        progressed = False

        if self._advance_int_map(self._hwm_produced, sig["produced"]):
            progressed = True
        new_techs = set(sig["researched_techs"]) - self._hwm_techs
        if new_techs:
            self._hwm_techs.update(new_techs)
            progressed = True
        if int(sig["unlocked_recipe_count"]) > self._hwm_recipes:
            self._hwm_recipes = int(sig["unlocked_recipe_count"])
            progressed = True
        if self._advance_int_map(self._hwm_placed, sig["placed_counts"]):
            progressed = True
        if self._advance_int_map(self._hwm_fueled, sig["fueled_counts"]):
            progressed = True
        if self._advance_int_map(self._hwm_working, sig["working_counts"]):
            progressed = True
        new_asm_recipes = set(sig["assembler_recipes"]) - self._hwm_asm_recipes
        if new_asm_recipes:
            self._hwm_asm_recipes.update(new_asm_recipes)
            progressed = True
        if int(sig["connected_logistics"]) > self._hwm_connected:
            self._hwm_connected = int(sig["connected_logistics"])
            progressed = True
        if self._advance_int_map(self._hwm_entity_inputs, sig["entity_inputs"]):
            progressed = True
        if self._advance_int_map(self._hwm_inventory, sig["inventory"]):
            progressed = True

        cur_res = sig["current_research"]
        if cur_res:
            if cur_res not in self._hwm_research_started:
                self._hwm_research_started.add(cur_res)
                progressed = True
            cur_prog = float(sig["research_progress"])
            if cur_prog > self._hwm_research_progress.get(cur_res, 0.0) + 1e-6:
                self._hwm_research_progress[cur_res] = cur_prog
                progressed = True

        if int(sig["scenario_level"]) > self._hwm_scenario_level:
            self._hwm_scenario_level = int(sig["scenario_level"])
            progressed = True
        if self._advance_int_map(self._hwm_scenario_delivered, sig["scenario_delivered"]):
            progressed = True
        new_ms = set(sig["milestones"]) - self._hwm_milestones
        if new_ms:
            self._hwm_milestones.update(new_ms)
            progressed = True

        if progressed:
            self.progress_steps += 1
            self.no_progress_streak = 0
        else:
            self.no_progress_streak += 1
            if self.no_progress_streak > self.max_no_progress_streak:
                self.max_no_progress_streak = self.no_progress_streak

        compact = {
            "produced_total": sig["produced_total"],
            "researched_techs_count": len(self._hwm_techs),
            "placed_total": sum(sig["placed_counts"].values()),
            "working_total": sum(sig["working_counts"].values()),
            "current_research": cur_res,
            "research_progress": sig["research_progress"],
            "milestones_count": len(self._hwm_milestones),
        }
        return progressed, self.no_progress_streak, compact


class AgentRunner:
    """Executes `(ObservationFormatter, Policy, MemoryHarness)` against `FactorioEnv` and records JSON trajectories."""

    def __init__(
        self,
        env: FactorioEnv,
        policy: Policy,
        *,
        formatter: ObservationFormatter | None = None,
        memory: MemoryHarness | None = None,
        goal: str = "",
        max_steps: int = 100,
        stall_patience: int | None = None,
        stop_condition: Callable[[dict[str, Any]], bool] | None = None,
        milestone_extractor: Callable[[Mapping[str, Any]], Sequence[str]] | None = None,
        record_replay_snapshots: bool = True,
    ) -> None:
        if stall_patience is not None and stall_patience < 0:
            raise ValueError("stall_patience must be non-negative or None")
        self.env = env
        self.policy = policy
        self.formatter: ObservationFormatter = formatter or getattr(policy, "formatter", None) or CompactJsonFormatter()
        self.memory: MemoryHarness = memory or SlidingWindowMemory()
        self.goal = goal or getattr(getattr(policy, "config", None), "goal", "")
        self.max_steps = max_steps
        self.stall_patience: int | None = (
            int(stall_patience) if (stall_patience is not None and int(stall_patience) > 0) else None
        )
        self.stop_condition = stop_condition
        self.milestone_extractor = milestone_extractor
        self.record_replay_snapshots = bool(record_replay_snapshots)

    def run(
        self,
        *,
        reset: bool = True,
        save_trajectory_path: str | Path | None = None,
    ) -> dict[str, Any]:
        try:
            return self._run_episode(reset, save_trajectory_path)
        except BaseException:
            if reset:
                self.env.close()
            raise

    def _run_episode(self, reset: bool, save_trajectory_path: str | Path | None) -> dict[str, Any]:
        t0 = time.monotonic()
        int_counters = (
            "invalid_outputs",
            "chat_calls",
            "systemone_calls",
            "system1_accepts",
            "system2_fallbacks",
            "stuck_detections",
            "systemone_input_tokens",
            "systemone_output_tokens",
            "chat_input_tokens",
            "chat_output_tokens",
            "workspace_tool_calls",
            "python_runs_count",
        )
        float_counters = ("systemone_latency_seconds", "chat_latency_seconds")
        before_int = {k: int(getattr(self.policy, k, 0)) for k in int_counters}
        before_float = {k: float(getattr(self.policy, k, 0.0)) for k in float_counters}
        state = self.env.reset() if reset else self.env.get_state()
        episode_start = time.monotonic()
        self.memory.reset(state, goal=self.goal)
        initial_tick = state.get("tick", 0)
        initial_snapshot = compact_state_for_prompt(state)
        init_ms = self.milestone_extractor(state) if self.milestone_extractor is not None else ()
        progress_tracker = ProgressTracker(state, initial_milestones=init_ms)

        history: list[dict[str, Any]] = []
        termination_reason = "max_steps"
        termination_detail: str | None = None
        succeeded_actions = 0

        for step_idx in range(self.max_steps):
            if step_idx == 0 and self.stop_condition is not None and self.stop_condition(state):
                termination_reason = "stop_condition_met"
                break

            if (state.get("scenario_info") or {}).get("game_finished"):
                termination_reason = "game_finished"
                break
            if (state.get("agent") or {}).get("initialized") is False:
                termination_reason = "agent_unavailable"
                break
            decision_start = time.monotonic()
            try:
                action = self.policy.select_action(
                    state, step_idx, history, memory=self.memory, formatter=self.formatter,
                )
            except InvalidPolicyOutput as exc:
                termination_reason = "invalid_policy_output"
                termination_detail = str(exc)
                break
            decision_seconds = time.monotonic() - decision_start
            if action is None:
                termination_reason = "policy_stopped"
                break

            tick_before = state.get("tick", 0)
            next_state, info = self.env.step(action)
            tick_after = next_state.get("tick", 0)
            action_result = info.get("action_result") or {}
            if (info.get("wall_timeout") or info["action_response"].get("ok") is False
                    or info["action_response"].get("accepted") is False):
                action_result = {**action_result, "ok": False,
                                 "reason": "wall_timeout" if info.get("wall_timeout") else
                                 info["action_response"].get("error") or info["action_response"].get("reason")}
            if action_result.get("ok") is True:
                succeeded_actions += 1

            record = {
                "step": step_idx,
                "tick_before": tick_before,
                "tick_after": tick_after,
                "tick_delta": tick_after - tick_before,
                "action": info["action"],
                "action_response": info["action_response"],
                "action_result": action_result,
                "wall_seconds": info["wall_seconds"],
                "wall_timeout": bool(info.get("wall_timeout")),
                "decision_seconds": round(decision_seconds, 6),
                "agent_position": next_state.get("agent", {}).get("position"),
                "inventory": next_state.get("agent", {}).get("inventory"),
            }
            decision_meta = getattr(self.policy, "last_decision_meta", None)
            if isinstance(decision_meta, Mapping):
                record["decision_meta"] = dict(decision_meta)
            self.memory.record_step(record, next_state)
            if self.record_replay_snapshots:
                mem_view = self.memory.render_for_prompt()
                snap_digest = compact_state_for_prompt(next_state, max_entities=48)
                reasoning_txt = getattr(self.policy, "last_reasoning_content", None)
                if isinstance(reasoning_txt, str) and len(reasoning_txt) > 4000:
                    reasoning_txt = reasoning_txt[:4000] + "\n...[truncated]"
                record["snapshot"] = {
                    "agent_position": (snap_digest.get("agent") or {}).get("position"),
                    "agent_health": (snap_digest.get("agent") or {}).get("health"),
                    "inventory": (snap_digest.get("agent") or {}).get("inventory"),
                    "nearby_entities": snap_digest.get("nearby_entities") or [],
                    "nearby_resources": snap_digest.get("nearby_resources") or [],
                    "production_stats": snap_digest.get("production_stats") or {},
                    "scenario": snap_digest.get("scenario") or {},
                    "milestones": list(mem_view.get("milestones") or []),
                    "ai_notes": mem_view.get("ai_notes", ""),
                    "ai_coords": dict(mem_view.get("ai_coords") or {}),
                    "python_runs": list(getattr(self.policy, "last_python_runs", ()) or ()),
                    "workspace_tool_trace": list(
                        getattr(self.policy, "last_workspace_tool_trace", ()) or ()
                    ),
                    "reasoning_content": reasoning_txt or "",
                }
            step_ms = (
                self.milestone_extractor(next_state) if self.milestone_extractor is not None else ()
            )
            made_progress, no_progress_streak, prog_summary = progress_tracker.update(
                next_state, milestones=step_ms
            )
            record["made_progress"] = made_progress
            record["no_progress_streak"] = no_progress_streak
            record["progress_signature"] = prog_summary

            history.append(record)
            state = next_state

            if self.stop_condition is not None and self.stop_condition(state):
                termination_reason = "stop_condition_met"
                break

            if self.stall_patience is not None and no_progress_streak >= self.stall_patience:
                termination_reason = "stalled"
                termination_detail = (
                    f"No deterministic progress for {no_progress_streak} consecutive steps "
                    f"(stall_patience={self.stall_patience})"
                )
                break

        end = time.monotonic()
        wall_total = round(end - t0, 4)
        cfg = getattr(self.env, "config", None)
        policy_cfg = getattr(self.policy, "config", None)
        final_tick = state.get("tick", 0)
        delta_int = {k: int(getattr(self.policy, k, 0)) - before_int[k] for k in int_counters}
        delta_float = {
            k: round(float(getattr(self.policy, k, 0.0)) - before_float[k], 6)
            for k in float_counters
        }
        mean_decision_ms = (
            round(1000.0 * sum(s["decision_seconds"] for s in history) / len(history), 3)
            if history
            else None
        )
        trajectory = {
            "harness_config": {
                "formatter": getattr(self.formatter, "name", type(self.formatter).__name__),
                "policy": getattr(self.policy, "name", type(self.policy).__name__),
                "memory": getattr(self.memory, "name", type(self.memory).__name__),
                "goal": self.goal,
                "environment": {k: getattr(cfg, k) for k in (
                    "mode", "scenario", "seed", "starting_items", "pause_when_idle", "game_speed",
                    "enable_space_age", "enable_recycler", "map_gen_overrides"
                ) if hasattr(cfg, k)},
                "policy_settings": {k: getattr(policy_cfg, k) for k in (
                    "model", "systemone_model", "systemone_mode", "confidence_threshold",
                    "confidence_margin_threshold", "stuck_threshold",
                    "enable_need_system2", "need_system2_threshold", "max_candidates",
                    "temperature", "max_tokens", "enable_thinking", "presence_penalty",
                    "reasoning_close_mode", "reserve_answer_tokens", "answer_reserve_tokens",
                    "post_thinking", "candidate_constrained", "enable_workspace_tools",
                    "max_tool_turns", "use_ai_coords", "use_systemone", "parse_retries"
                ) if hasattr(policy_cfg, k)},
                "action_interface": getattr(getattr(self.policy, "action_interface", None), "name", None),
                "max_steps": self.max_steps,
                "stall_patience": self.stall_patience,
                "max_entities": getattr(self.formatter, "max_entities", None),
                "max_plan_notes": getattr(self.memory, "max_plan_notes", None),
            },
            "termination_reason": termination_reason,
            **({"termination_detail": termination_detail} if termination_detail is not None else {}),
            "metrics": {
                "steps_executed": len(history),
                "progress_steps": progress_tracker.progress_steps,
                "no_progress_streak_final": progress_tracker.no_progress_streak,
                "max_no_progress_streak": progress_tracker.max_no_progress_streak,
                "actions_succeeded": succeeded_actions,
                "action_success_rate": round(succeeded_actions / len(history), 4)
                if history
                else None,
                "error_rate": round(1.0 - (succeeded_actions / len(history)), 4)
                if history
                else None,
                "wall_timeouts": sum(step["wall_timeout"] for step in history),
                "episode_seconds": round(end - episode_start, 4),
                "setup_seconds": round(episode_start - t0, 4),
                "mean_decision_ms": mean_decision_ms,
                **delta_int,
                **delta_float,
                "total_input_tokens": delta_int["systemone_input_tokens"] + delta_int["chat_input_tokens"],
                "total_output_tokens": delta_int["systemone_output_tokens"] + delta_int["chat_output_tokens"],
                "initial_tick": initial_tick,
                "final_tick": final_tick,
                "elapsed_game_ticks": final_tick - initial_tick,
                "wall_seconds": wall_total,
                "final_inventory": state.get("agent", {}).get("inventory", {}),
                "production_stats": state.get("production_stats", {}),
            },
            "initial_state": initial_snapshot,
            "final_state": compact_state_for_prompt(state),
            "memory_summary": self.memory.render_for_prompt(),
            "steps": history,
        }

        if save_trajectory_path is not None:
            out = Path(save_trajectory_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                json.dumps(trajectory, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        return trajectory
