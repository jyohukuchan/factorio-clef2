"""Phase 5 (A-378) unit & live-Factorio physics tests for Tier 3 & Tier 4 curriculum."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from factorio_clef2.ab_bench import (
    build_task_spec,
    extract_task_milestones,
    find_connected_iron_smelt_pairs,
    is_auto_smelt_chain_complete,
    is_red_science_complete,
    parse_args,
)
from factorio_clef2.candidates import CandidateActionGenerator, max_craftable_count
from factorio_clef2.env import FactorioEnv, FactorioEnvConfig
from factorio_clef2.factorio_recipes import (
    RAW_RESOURCES,
    RECIPES,
    SMELTING,
    adjacent_furnace_center,
    drill_drop_position,
    drill_drop_tile,
    is_drill_feeding_furnace,
    is_point_in_entity,
    total_raw_materials,
)
from factorio_clef2.runner import parse_candidate_selection_response
from factorio_clef2.workspace import AIWorkspace


def _make_state(
    *,
    pos: tuple[float, float] = (58.0, 10.0),
    inv: dict[str, int] | None = None,
    entities: list[dict[str, Any]] | None = None,
    resources: list[dict[str, Any]] | None = None,
    produced: dict[str, int] | None = None,
    force_entity_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "tick": 1200,
        "surface": "nauvis",
        "scenario_info": {"level_name": "freeplay"},
        "agent": {
            "initialized": True,
            "position": {"x": pos[0], "y": pos[1]},
            "reach_distance": 10.0,
            "build_distance": 10.0,
            "inventory": dict(inv or {}),
        },
        "nearby_entities": list(entities or []),
        "nearby_resources": list(resources or []),
        "production_stats": {"produced": dict(produced or {}), "consumed": {}},
        "force_entity_summary": dict(force_entity_summary or {}),
        "research": {"current": None, "progress": 0.0},
    }


def test_factorio_recipes_copper_red_science_and_drill_drop_geometry() -> None:
    assert "copper-ore" in RAW_RESOURCES
    assert SMELTING["copper-plate"]["input"] == "copper-ore"
    assert RECIPES["automation-science-pack"]["ingredients"] == {
        "copper-plate": 1,
        "iron-gear-wheel": 1,
    }
    assert total_raw_materials("automation-science-pack", 2) == {
        "copper-ore": 2,
        "iron-ore": 4,
    }
    assert total_raw_materials(
        "automation-science-pack",
        2,
        inventory={"copper-plate": 1, "iron-plate": 2},
    ) == {"copper-ore": 1, "iron-ore": 2}

    # Verify all 4 cardinal directions for 2x2 burner-mining-drill at (60, 10)
    expected = {
        "north": ((59.65, 8.7), (59, 8), (60.0, 8.0)),
        "east": ((61.3, 9.65), (61, 9), (62.0, 10.0)),
        "south": ((60.35, 11.3), (60, 11), (60.0, 12.0)),
        "west": ((58.7, 10.35), (58, 10), (58.0, 10.0)),
    }
    for direction, (exp_drop, exp_tile, exp_furnace) in expected.items():
        dp = drill_drop_position(60.0, 10.0, direction)
        assert dp == exp_drop
        assert drill_drop_tile(60.0, 10.0, direction) == exp_tile
        fc = adjacent_furnace_center(60.0, 10.0, direction)
        assert fc == exp_furnace
        assert is_point_in_entity(dp[0], dp[1], fc[0], fc[1], entity_name="stone-furnace")

        drill = {"unit_number": 10, "name": "burner-mining-drill", "position": {"x": 60.0, "y": 10.0}, "direction": direction}
        furnace_ok = {"unit_number": 20, "name": "stone-furnace", "position": {"x": fc[0], "y": fc[1]}}
        furnace_wrong = {"unit_number": 21, "name": "stone-furnace", "position": {"x": 70.0, "y": 10.0}}
        furnace_overlap = {"unit_number": 22, "name": "stone-furnace", "position": {"x": 60.0, "y": 10.0}}
        assert is_drill_feeding_furnace(drill, furnace_ok) is True
        assert is_drill_feeding_furnace(drill, furnace_wrong) is False
        assert is_drill_feeding_furnace(drill, furnace_overlap) is False


def test_workspace_run_python_top_level_recipe_and_drop_helpers(tmp_path: Path) -> None:
    ws = AIWorkspace(root_dir=tmp_path / "ws")
    res = ws.run_python(
        "print(total_raw_materials('automation-science-pack', 2))\n"
        "print(adjacent_furnace_center(59, 6, 'south'))\n"
        "print(drill_drop_tile(59, 6, 'south'))\n"
        "print(RECIPES['automation-science-pack']['ingredients'])\n"
    )
    assert res.ok, res.stderr
    lines = [ln.strip() for ln in res.stdout.strip().splitlines()]
    assert lines[0] == "{'copper-ore': 2, 'iron-ore': 4}"
    assert lines[1] == "(59.0, 8.0)"
    assert lines[2] == "(59, 7)"
    assert "copper-plate" in lines[3]


def test_candidates_tier3_directional_and_tier4_red_science() -> None:
    gen = CandidateActionGenerator(max_candidates=16)

    # 1. automation-science-pack appears in craft candidates even with many iron/copper crafts available
    st_red = _make_state(inv={"iron-plate": 12, "copper-plate": 4, "stone": 10, "wood": 5})
    assert max_craftable_count("automation-science-pack", st_red["agent"]["inventory"], frozenset(RECIPES.keys())) == 4
    c_red = gen.generate(st_red)
    craft_recipes = [c.action["recipe"] for c in c_red.candidates if c.action["cmd"] == "craft"]
    assert "automation-science-pack" in craft_recipes
    assert "burner-mining-drill" in craft_recipes

    # 2. Holding stone-furnace near an existing drill -> aligned output candidate + step-aside when standing on output
    drill = {
        "unit_number": 31,
        "name": "burner-mining-drill",
        "type": "mining-drill",
        "position": {"x": 59.0, "y": 6.0},
        "distance": 2.5,
        "direction": "south",
        "status": "no_fuel",
        "mining_target": "iron-ore",
        "drop_position": {"x": 59.35, "y": 7.3},
    }
    st_align = _make_state(
        pos=(59.0, 8.2),  # standing directly on the south furnace slot (59, 8)
        inv={"stone-furnace": 1, "coal": 5},
        entities=[drill],
    )
    c_align = gen.generate(st_align)
    assert any(
        c.action["cmd"] == "place_entity"
        and c.action["item"] == "stone-furnace"
        and c.action["x"] == 59.0
        and c.action["y"] == 8.0
        and c.action["find_non_colliding"] is False
        for c in c_align.candidates
    )
    assert any(
        c.action["cmd"] == "walk_to" and "Step aside" in c.description
        for c in c_align.candidates
    )
    assert any(
        c.action["cmd"] == "insert_item" and c.action["unit_number"] == 31 and c.action["item"] == "coal"
        for c in c_align.candidates
    )

    # 3. Unfueled drill is prioritized ahead of already-fueled furnace in insert_item
    fueled_furnace = {
        "unit_number": 10,
        "name": "stone-furnace",
        "type": "furnace",
        "position": {"x": 59.0, "y": 8.0},
        "distance": 1.5,
        "status": "working",
        "inventories": {"fuel": {"coal": 5}, "input": {"iron-ore": 5}},
    }
    st_fuel = _make_state(
        pos=(58.0, 7.0),
        inv={"coal": 5},
        entities=[fueled_furnace, drill],
    )
    c_fuel = gen.generate(st_fuel)
    insert_cands = [c for c in c_fuel.candidates if c.action["cmd"] == "insert_item"]
    assert insert_cands[0].action["unit_number"] == 31

    # 4. Holding burner-mining-drill near iron-ore exposes cardinal directions
    st_drill = _make_state(
        pos=(58.0, 8.0),
        inv={"burner-mining-drill": 1},
        resources=[{"name": "iron-ore", "nearest": {"x": 58.5, "y": 5.5}, "distance": 2.55, "total_amount": 10000}],
    )
    c_drill = gen.generate(st_drill)
    drill_dirs = {
        c.action["direction"]
        for c in c_drill.candidates
        if c.action["cmd"] == "place_entity" and c.action["item"] == "burner-mining-drill"
    }
    assert {"south", "east", "west", "north"}.issubset(drill_dirs)


def test_parse_candidate_selection_allows_validated_custom_place_entity() -> None:
    gen = CandidateActionGenerator(max_candidates=16)
    st = _make_state(
        pos=(58.0, 8.0),
        inv={"stone-furnace": 1, "coal": 5},
    )
    cands = gen.generate(st)

    # Allowed: stone-furnace IS legally placeable in candidate_set
    idx, act, note = parse_candidate_selection_response(
        '{"cmd":"place_entity","item":"stone-furnace","x":59.0,"y":8.0,"direction":"north","find_non_colliding":false,"plan_note":"align furnace to drill"}',
        cands,
    )
    assert 0 <= idx < len(cands)
    assert act == {
        "cmd": "place_entity",
        "item": "stone-furnace",
        "x": 59.0,
        "y": 8.0,
        "direction": "north",
        "find_non_colliding": False,
    }
    assert note == "align furnace to drill"

    # Rejected: item not legally placeable in candidate_set, or non-place_entity cmd
    for bad in (
        '{"cmd":"place_entity","item":"burner-mining-drill","x":59.0,"y":6.0,"direction":"south"}',
        '{"cmd":"craft","recipe":"stone-furnace","count":1}',
        '{"cmd":"place_entity","item":"stone-furnace","x":59.0,"y":8.0,"direction":"diagonal"}',
        '{"cmd":"place_entity","item":"stone-furnace","x":true,"y":8.0}',
    ):
        with pytest.raises(ValueError):
            parse_candidate_selection_response(bad, cands)


def test_tier3_and_tier4_strict_stop_conditions_milestones_and_cli() -> None:
    # Tier 3: freeplay_auto_smelt_chain
    t3 = build_task_spec("freeplay_auto_smelt_chain", seed=12345, max_steps=60)
    assert t3.name == "freeplay_auto_smelt_chain"
    assert t3.max_steps == 60

    furnace_at_drop = {
        "unit_number": 20,
        "name": "stone-furnace",
        "type": "furnace",
        "position": {"x": 59.0, "y": 8.0},
        "direction": "north",
        "status": "working",
        "inventories": {"fuel": {"coal": 3}, "output": {"iron-plate": 2}},
    }
    drill_ok = {
        "unit_number": 10,
        "name": "burner-mining-drill",
        "type": "mining-drill",
        "position": {"x": 59.0, "y": 6.0},
        "direction": "south",
        "mining_target": "iron-ore",
        "drop_position": {"x": 59.35, "y": 7.3},
        "drop_target_unit_number": 20,
        "status": "working",
        "inventories": {"fuel": {"coal": 4}},
    }

    # Manual smelting alone (no drill) -> False
    assert t3.stop_condition(_make_state(entities=[furnace_at_drop], produced={"iron-plate": 20})) is False

    # Misaligned furnace (not at drop tile) -> False
    furnace_far = {**furnace_at_drop, "unit_number": 25, "position": {"x": 65.0, "y": 8.0}}
    drill_no_target = {k: v for k, v in drill_ok.items() if k != "drop_target_unit_number"}
    assert t3.stop_condition(_make_state(entities=[drill_no_target, furnace_far], produced={"iron-plate": 10})) is False

    # Drill on stone instead of iron-ore -> False
    drill_stone = {**drill_ok, "mining_target": "stone"}
    assert t3.stop_condition(_make_state(entities=[drill_stone, furnace_at_drop], produced={"iron-plate": 10})) is False

    # Unfueled drill -> False
    drill_unfueled = {**drill_ok, "status": "no_fuel", "inventories": {}}
    assert t3.stop_condition(_make_state(entities=[drill_unfueled, furnace_at_drop], produced={"iron-plate": 10})) is False

    # Unfueled furnace -> False
    furnace_unfueled = {**furnace_at_drop, "status": "no_fuel", "inventories": {"output": {"iron-plate": 5}}}
    assert t3.stop_condition(_make_state(entities=[drill_ok, furnace_unfueled], produced={"iron-plate": 10})) is False

    # Too few plates (< 5) -> False
    assert t3.stop_condition(_make_state(entities=[drill_ok, furnace_at_drop], inv={"iron-plate": 2}, produced={"iron-plate": 4})) is False

    # All conditions satisfied -> True (both via produced >= 5 and via inv + furnace output >= 5)
    st_t3_pass = _make_state(entities=[drill_ok, furnace_at_drop], inv={"iron-plate": 3}, produced={"iron-plate": 5})
    assert len(find_connected_iron_smelt_pairs(st_t3_pass)) == 1
    assert is_auto_smelt_chain_complete(st_t3_pass) is True
    assert t3.stop_condition(st_t3_pass) is True

    st_t3_inv_plus_out = _make_state(entities=[drill_ok, furnace_at_drop], inv={"iron-plate": 3}, produced={"iron-plate": 0})
    assert t3.stop_condition(st_t3_inv_plus_out) is True

    # Tier 3 milestones
    traj_t3 = {
        "metrics": {"production_stats": {"produced": {"stone": 10, "iron-ore": 10, "coal": 5, "stone-furnace": 2, "iron-plate": 10, "burner-mining-drill": 1}}},
        "final_state": st_t3_pass,
        "steps": [
            {"action": {"cmd": "place_entity", "item": "burner-mining-drill"}, "action_result": {"ok": True}},
            {"action": {"cmd": "place_entity", "item": "stone-furnace"}, "action_result": {"ok": True}},
        ],
    }
    ms_t3 = extract_task_milestones("freeplay_auto_smelt_chain", traj_t3)
    assert "drill_furnace_aligned" in ms_t3
    assert "auto_smelt_chain_active" in ms_t3

    # Tier 4: freeplay_red_science
    t4 = build_task_spec("freeplay_red_science", seed=12345, max_steps=75)
    assert t4.name == "freeplay_red_science"
    assert t4.max_steps == 75

    # 2 red science without fueled drill -> False
    assert t4.stop_condition(
        _make_state(
            inv={"automation-science-pack": 2},
            produced={"iron-plate": 6, "copper-plate": 2, "automation-science-pack": 2},
            entities=[drill_unfueled],
        )
    ) is False

    # 1 red science with fueled drill -> False
    assert t4.stop_condition(
        _make_state(
            inv={"automation-science-pack": 1},
            produced={"iron-plate": 6, "copper-plate": 2, "automation-science-pack": 1},
            entities=[drill_ok],
        )
    ) is False

    # 2 red science + fueled drill nearby -> True
    st_t4_pass = _make_state(
        inv={"automation-science-pack": 2},
        produced={"stone": 10, "iron-ore": 15, "copper-ore": 5, "coal": 5, "iron-plate": 13, "copper-plate": 2, "stone-furnace": 2, "burner-mining-drill": 1, "automation-science-pack": 2},
        entities=[drill_ok],
    )
    assert is_red_science_complete(st_t4_pass) is True
    assert t4.stop_condition(st_t4_pass) is True

    # 2 red science + fueled drill far away (>64 tiles, tracked in force_entity_summary) -> True
    st_t4_far_drill = _make_state(
        inv={"automation-science-pack": 2},
        produced={"iron-plate": 13, "copper-plate": 2, "automation-science-pack": 2},
        entities=[],
        force_entity_summary={"burner-mining-drill": {"count": 1, "fueled": 1}},
    )
    assert t4.stop_condition(st_t4_far_drill) is True

    ms_t4 = extract_task_milestones(
        "freeplay_red_science",
        {"metrics": {"production_stats": st_t4_pass["production_stats"], "final_inventory": st_t4_pass["agent"]["inventory"]}, "final_state": st_t4_pass, "steps": []},
    )
    for expected_m in ("gathered_copper_ore", "smelted_copper_plate", "fueled_burner_mining_drill", "crafted_red_science_1", "crafted_red_science_2"):
        assert expected_m in ms_t4

    # CLI accepts both new tasks
    args3 = parse_args(["--task", "freeplay_auto_smelt_chain", "--max-steps", "60"])
    args4 = parse_args(["--task", "freeplay_red_science", "--max-steps", "75"])
    assert args3.task == "freeplay_auto_smelt_chain"
    assert args4.task == "freeplay_red_science"


def test_e2e_phase5_obs_drop_position_and_force_summary() -> None:
    """Verify updated obs.lua runs cleanly on headless Factorio 2.1.25 and exposes new fields."""
    cfg = FactorioEnvConfig(
        mode="freeplay",
        seed=12345,
        starting_items="none",
        enable_recycler=False,
        pause_when_idle=True,
        game_speed=4.0,
    )
    with FactorioEnv(cfg) as env:
        st = env.reset()
        assert st["ok"] is True
        assert "force_entity_summary" in st
        assert isinstance(st["force_entity_summary"], dict)
        # Verify stone furnace placement works and updates force_entity_summary + fuel_count
        st, info = env.step({"cmd": "mine_nearest", "resource_name": "stone", "count": 5, "max_ticks": 1800})
        assert info["action_result"]["ok"] is True
        st, info = env.step({"cmd": "craft", "recipe": "stone-furnace", "count": 1, "max_ticks": 600})
        assert info["action_result"]["ok"] is True
        pos = st["agent"]["position"]
        st, info = env.step(
            {
                "cmd": "place_entity",
                "item": "stone-furnace",
                "x": round(pos["x"] + 2.0, 2),
                "y": round(pos["y"], 2),
                "direction": "north",
                "find_non_colliding": True,
                "search_radius": 6,
            }
        )
        assert info["action_result"]["ok"] is True
        summary = st.get("force_entity_summary") or {}
        assert summary.get("stone-furnace", {}).get("count", 0) >= 1
        assert summary.get("stone-furnace", {}).get("fueled", 0) == 0
