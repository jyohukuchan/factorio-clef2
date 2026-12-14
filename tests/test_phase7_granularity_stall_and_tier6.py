"""Phase 7 unit & live-Factorio 2.1.25 tests: batch granularity, obstructed mining fix, stall cutoff, and Tier 6."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from factorio_clef2.ab_bench import (
    DEFAULT_STALL_PATIENCE,
    TASK_DEFAULT_MAX_STEPS,
    build_task_spec,
    extract_task_milestones,
    is_red_science_auto_complete,
    parse_args,
)
from factorio_clef2.candidates import CandidateActionGenerator
from factorio_clef2.env import FactorioEnv, FactorioEnvConfig
from factorio_clef2.factorio_recipes import (
    ENTITIES,
    can_poles_connect,
    check_grid_overlap,
    inserter_direction_for_transfer,
    inserter_positions,
    is_entity_in_pole_supply,
    red_science_auto_layout,
    steam_power_layout,
)
from factorio_clef2.runner import (
    AgentRunner,
    ProgressTracker,
    RuleBasedPolicy,
    compute_progress_signature,
)
from factorio_clef2.workspace import AIWorkspace


def _make_state(
    *,
    tick: int = 1200,
    pos: tuple[float, float] = (-36.0, 22.0),
    inv: dict[str, int] | None = None,
    entities: list[dict[str, Any]] | None = None,
    resources: list[dict[str, Any]] | None = None,
    available_recipes: list[str] | None = None,
    tech_tree: list[dict[str, Any]] | None = None,
    available_technologies: list[str] | None = None,
    nearby_water: dict[str, Any] | None = None,
    nearby_wood: dict[str, Any] | None = None,
    research: dict[str, Any] | None = None,
    produced: dict[str, int] | None = None,
    force_entity_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    st: dict[str, Any] = {
        "tick": tick,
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
        "research": dict(research or {"current": None, "progress": 0.0}),
        "last_action_result": None,
    }
    if available_recipes is not None:
        st["available_recipes"] = list(available_recipes)
    if tech_tree is not None:
        st["tech_tree"] = list(tech_tree)
    if available_technologies is not None:
        st["available_technologies"] = list(available_technologies)
    if nearby_water is not None:
        st["nearby_water"] = dict(nearby_water)
    if nearby_wood is not None:
        st["nearby_wood"] = dict(nearby_wood)
    return st


def test_phase7_batch_granularity_candidates_and_tier6_actions() -> None:
    gen = CandidateActionGenerator(max_candidates=24)

    # 1. mine_nearest exposes 5 / 15 / 25 player-equivalent batch sizes without candidate explosion
    st_mine = _make_state(
        resources=[
            {"name": "iron-ore", "nearest": {"x": 10.0, "y": 0.0}, "distance": 10.0, "total_amount": 50000},
            {"name": "copper-ore", "nearest": {"x": 15.0, "y": 0.0}, "distance": 15.0, "total_amount": 50000},
            {"name": "coal", "nearest": {"x": 20.0, "y": 0.0}, "distance": 20.0, "total_amount": 50000},
            {"name": "stone", "nearest": {"x": 25.0, "y": 0.0}, "distance": 25.0, "total_amount": 50000},
        ],
        nearby_wood={"nearest": {"x": 8.0, "y": 2.0}, "distance": 8.2, "tree_count": 20},
    )
    c_mine = gen.generate(st_mine)
    assert len(c_mine) <= 24
    iron_counts = {
        c.action["count"]
        for c in c_mine.candidates
        if c.action["cmd"] == "mine_nearest" and c.action["resource_name"] == "iron-ore"
    }
    assert {5, 15, 25}.issubset(iron_counts)

    # 2. insert_item / take_item scale up to 50 and support player-placed automation chests
    furnace = {
        "unit_number": 10,
        "name": "stone-furnace",
        "type": "furnace",
        "position": {"x": -35.0, "y": 22.0},
        "distance": 1.0,
        "status": "no_ingredients",
        "inventories": {"fuel": {"coal": 5}, "output": {"iron-plate": 45}},
    }
    chest = {
        "unit_number": 11,
        "name": "wooden-chest",
        "type": "container",
        "position": {"x": -34.0, "y": 22.0},
        "distance": 2.0,
        "inventories": {"chest": {"copper-plate": 40}},
    }
    asm = {
        "unit_number": 12,
        "name": "assembling-machine-1",
        "type": "assembling-machine",
        "position": {"x": -33.0, "y": 22.0},
        "distance": 3.0,
        "status": "no_recipe",
        "inventories": {},
    }
    lab = {
        "unit_number": 13,
        "name": "lab",
        "type": "lab",
        "position": {"x": -37.0, "y": 22.0},
        "distance": 1.0,
        "status": "no_ingredients",
        "inventories": {},
    }
    unlocked_all = [
        "stone-furnace",
        "iron-gear-wheel",
        "copper-cable",
        "electronic-circuit",
        "pipe",
        "transport-belt",
        "inserter",
        "small-electric-pole",
        "wooden-chest",
        "lab",
        "assembling-machine-1",
        "automation-science-pack",
    ]
    st_ops = _make_state(
        inv={"iron-ore": 60, "copper-plate": 35, "iron-plate": 60, "automation-science-pack": 12, "coal": 30},
        entities=[furnace, chest, asm, lab],
        available_recipes=unlocked_all,
        available_technologies=["logistics", "electric-mining-drill"],
    )
    c_ops = gen.generate(st_ops)
    assert any(
        c.action["cmd"] == "take_item" and c.action["unit_number"] == 10 and c.action["count"] == 45
        for c in c_ops.candidates
    )
    assert any(
        c.action["cmd"] == "take_item" and c.action["unit_number"] == 11 and c.action["count"] == 40
        for c in c_ops.candidates
    )
    assert any(
        c.action["cmd"] == "insert_item" and c.action["unit_number"] == 10 and c.action["item"] == "iron-ore" and c.action["count"] == 50
        for c in c_ops.candidates
    )
    assert any(
        c.action["cmd"] == "insert_item" and c.action["unit_number"] == 13 and c.action["item"] == "automation-science-pack" and c.action["count"] == 12
        for c in c_ops.candidates
    )
    assert any(
        c.action["cmd"] == "set_recipe" and c.action["unit_number"] == 12 and c.action["recipe"] == "automation-science-pack"
        for c in c_ops.candidates
    )

    # 3. craft supports 1 / 5 / 10 for intermediate materials and automation-science-pack
    st_craft = _make_state(
        inv={"iron-plate": 60, "copper-plate": 20},
        available_recipes=unlocked_all,
    )
    c_craft = gen.generate(st_craft)
    pack_counts = {
        c.action["count"]
        for c in c_craft.candidates
        if c.action["cmd"] == "craft" and c.action["recipe"] == "automation-science-pack"
    }
    assert {1, 5, 10}.issubset(pack_counts)
    gear_counts = {
        c.action["count"]
        for c in c_craft.candidates
        if c.action["cmd"] == "craft" and c.action["recipe"] == "iron-gear-wheel"
    }
    assert 1 in gear_counts and 10 in gear_counts


def test_tier6_geometry_helpers_and_workspace_sandbox(tmp_path: Path) -> None:
    assert ENTITIES["small-electric-pole"]["supply_radius"] == 2.5
    assert ENTITIES["small-electric-pole"]["wire_reach"] == 7.5
    assert inserter_direction_for_transfer((10.0, 0.0), (8.0, 0.0)) == "east"
    assert inserter_direction_for_transfer((8.0, 0.0), (10.0, 0.0)) == "west"
    assert inserter_direction_for_transfer((0.0, -2.0), (0.0, 2.0)) == "north"
    assert inserter_direction_for_transfer((0.0, 2.0), (0.0, -2.0)) == "south"

    pts = inserter_positions(10.0, 5.0, "east")
    assert pts["pickup"] == (11.0, 5.0)
    assert pts["drop"] == (8.8, 5.0)

    # Verify zero overlap and full electric coverage for red_science_auto_layout attached to steam_power_layout
    power = steam_power_layout(-43.5, 26.5, "west")
    lab_spec = power["lab"]
    auto = red_science_auto_layout(lab_spec["x"], lab_spec["y"], side="east")
    placements = [
        {"name": "lab", "x": auto["lab"]["x"], "y": auto["lab"]["y"]},
        {"name": "inserter", "x": auto["output_inserter"]["x"], "y": auto["output_inserter"]["y"]},
        {"name": "assembling-machine-1", "x": auto["assembling-machine-1"]["x"], "y": auto["assembling-machine-1"]["y"]},
        {"name": "inserter", "x": auto["input_inserter"]["x"], "y": auto["input_inserter"]["y"]},
        {"name": "wooden-chest", "x": auto["input_chest"]["x"], "y": auto["input_chest"]["y"]},
        {"name": "small-electric-pole", "x": auto["small-electric-pole"]["x"], "y": auto["small-electric-pole"]["y"]},
    ]
    assert check_grid_overlap(placements) == []

    pole = auto["small-electric-pole"]
    steam_pole = power["small-electric-pole"]
    assert can_poles_connect(pole["x"], pole["y"], steam_pole["x"], steam_pole["y"]) is True
    for ent_key, ent_name in (
        ("output_inserter", "inserter"),
        ("assembling-machine-1", "assembling-machine-1"),
        ("input_inserter", "inserter"),
    ):
        assert is_entity_in_pole_supply(
            pole["x"], pole["y"], auto[ent_key]["x"], auto[ent_key]["y"], entity_name=ent_name
        ) is True

    # Verify run_python sandbox pre-binds all new helpers without NameError
    ws = AIWorkspace(root_dir=tmp_path / "ws")
    res = ws.run_python(
        "lay = red_science_auto_layout(-37.5, 22.5, side='east')\n"
        "print(lay['output_inserter']['direction'], lay['assembling-machine-1']['x'])\n"
        "print(can_poles_connect(-39.5, 22.5, lay['small-electric-pole']['x'], lay['small-electric-pole']['y']))\n"
    )
    assert res.ok, res.stderr
    lines = [ln.strip() for ln in res.stdout.strip().splitlines()]
    assert lines[0] == "east -33.5"
    assert lines[1] == "True"


def test_progress_tracker_and_runner_stall_early_termination() -> None:
    st0 = _make_state(tick=100, inv={"iron-ore": 5}, produced={"iron-ore": 5})
    tracker = ProgressTracker(st0)

    # Identical state -> no progress
    prog, streak, sig = tracker.update(st0)
    assert prog is False and streak == 1
    assert sig["produced_total"] == 5

    # Oscillating inventory downward and back up to already-seen HWM -> no progress
    st_low = _make_state(tick=200, inv={"iron-ore": 2}, produced={"iron-ore": 5})
    assert tracker.update(st_low)[0] is False
    assert tracker.update(st0)[0] is False
    assert tracker.no_progress_streak == 3

    # Genuine new production -> resets streak
    st_prog = _make_state(tick=300, inv={"iron-ore": 10}, produced={"iron-ore": 10})
    prog, streak, _ = tracker.update(st_prog)
    assert prog is True and streak == 0

    # End-to-end AgentRunner stall termination on a dummy env
    class _DummyEnv:
        def __init__(self, states: list[dict[str, Any]]) -> None:
            self._states = states
            self._idx = 0
            self.config = type("Cfg", (), {"mode": "freeplay", "seed": 12345})()

        def reset(self) -> dict[str, Any]:
            self._idx = 0
            return self._states[0]

        def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
            self._idx = min(self._idx + 1, len(self._states) - 1)
            st = self._states[self._idx]
            return st, {
                "action": action,
                "action_response": {"ok": True, "accepted": True},
                "action_result": {"ok": True, "status": "completed"},
                "wall_seconds": 0.01,
                "wall_timeout": False,
            }

        def close(self) -> None:
            pass

    # 1 progress step then 3 stalled steps with stall_patience=3 -> stops at step 4 with termination_reason='stalled'
    states = [
        _make_state(tick=100, produced={"iron-ore": 5}),
        _make_state(tick=200, produced={"iron-ore": 10}),
        _make_state(tick=300, produced={"iron-ore": 10}),
        _make_state(tick=400, produced={"iron-ore": 10}),
        _make_state(tick=500, produced={"iron-ore": 10}),
        _make_state(tick=600, produced={"iron-ore": 10}),
    ]
    pol = RuleBasedPolicy(fn=lambda _s, _i, _h: {"cmd": "wait_ticks", "ticks": 60})
    runner = AgentRunner(_DummyEnv(states), pol, max_steps=10, stall_patience=3)  # type: ignore[arg-type]
    traj = runner.run(reset=True)
    assert traj["termination_reason"] == "stalled"
    assert traj["metrics"]["steps_executed"] == 4
    assert traj["metrics"]["progress_steps"] == 1
    assert traj["metrics"]["no_progress_streak_final"] == 3
    assert traj["harness_config"]["stall_patience"] == 3
    assert compute_progress_signature(states[1])["produced_total"] == 10


def test_tier6_red_science_auto_stop_condition_milestones_and_defaults() -> None:
    assert TASK_DEFAULT_MAX_STEPS["freeplay_red_science"] == 140
    assert TASK_DEFAULT_MAX_STEPS["freeplay_steam_lab"] == 160
    assert TASK_DEFAULT_MAX_STEPS["freeplay_red_science_auto"] == 220

    ns_t4 = parse_args(["--task", "freeplay_red_science"])
    assert ns_t4.max_steps == 140 and ns_t4.stall_patience == DEFAULT_STALL_PATIENCE
    ns_t5 = parse_args(["--task", "freeplay_steam_lab"])
    assert ns_t5.max_steps == 160
    ns_t6 = parse_args(["--task", "freeplay_red_science_auto", "--stall-patience", "30"])
    assert ns_t6.max_steps == 220 and ns_t6.stall_patience == 30

    t6 = build_task_spec("freeplay_red_science_auto", seed=12345)
    assert t6.max_steps == 220 and t6.stall_patience == DEFAULT_STALL_PATIENCE

    base_ents = [
        {"unit_number": 1, "name": "offshore-pump", "type": "offshore-pump", "position": {"x": -43.5, "y": 26.5}, "status": "working"},
        {"unit_number": 2, "name": "boiler", "type": "boiler", "position": {"x": -41.5, "y": 26.0}, "status": "working", "inventories": {"fuel": {"coal": 10}}},
        {"unit_number": 3, "name": "steam-engine", "type": "generator", "position": {"x": -41.5, "y": 22.5}, "status": "working", "electric_network_id": 1},
        {"unit_number": 4, "name": "small-electric-pole", "type": "electric-pole", "position": {"x": -39.5, "y": 22.5}, "electric_network_id": 1},
        {"unit_number": 5, "name": "lab", "type": "lab", "position": {"x": -37.5, "y": 22.5}, "status": "working", "electric_network_id": 1, "inventories": {"input": {"automation-science-pack": 2}}},
        {"unit_number": 6, "name": "inserter", "type": "inserter", "position": {"x": -35.5, "y": 22.5}, "direction": "east", "status": "working", "electric_network_id": 1, "pickup_target_unit_number": 7, "drop_target_unit_number": 5},
        {"unit_number": 7, "name": "assembling-machine-1", "type": "assembling-machine", "position": {"x": -33.5, "y": 22.5}, "status": "working", "recipe": "automation-science-pack", "electric_network_id": 1, "inventories": {"input": {"copper-plate": 4, "iron-gear-wheel": 4}}},
        {"unit_number": 8, "name": "inserter", "type": "inserter", "position": {"x": -31.5, "y": 22.5}, "direction": "east", "status": "working", "electric_network_id": 1, "pickup_target_unit_number": 9, "drop_target_unit_number": 7},
        {"unit_number": 9, "name": "wooden-chest", "type": "container", "position": {"x": -30.5, "y": 22.5}, "inventories": {"chest": {"copper-plate": 10, "iron-gear-wheel": 10}}},
    ]
    tech_auto_done = [{"name": "automation", "researched": True}]

    # Missing assembler recipe -> False
    no_rec = [dict(e) for e in base_ents]
    no_rec[6] = {**no_rec[6], "recipe": None}
    assert is_red_science_auto_complete(_make_state(entities=no_rec, tech_tree=tech_auto_done, research={"current": "logistics", "progress": 0.05})) is False

    # Unpowered assembler (wrong network) -> False
    unpow = [dict(e) for e in base_ents]
    unpow[6] = {**unpow[6], "electric_network_id": 99}
    assert is_red_science_auto_complete(_make_state(entities=unpow, tech_tree=tech_auto_done, research={"current": "logistics", "progress": 0.05})) is False

    # Missing inserters -> False
    no_ins = [e for e in base_ents if e["type"] != "inserter"]
    assert is_red_science_auto_complete(_make_state(entities=no_ins, tech_tree=tech_auto_done, research={"current": "logistics", "progress": 0.05})) is False

    # No active research -> False
    assert is_red_science_auto_complete(_make_state(entities=base_ents, tech_tree=tech_auto_done, research={"current": None, "progress": 0.0})) is False

    # Full working automated red-science line + logistics research progressing -> True
    st_pass = _make_state(
        entities=base_ents,
        tech_tree=tech_auto_done,
        research={"current": "logistics", "progress": 0.04},
        produced={"iron-plate": 150, "copper-plate": 40, "wood": 4, "lab": 1, "assembling-machine-1": 1, "automation-science-pack": 12},
    )
    assert is_red_science_auto_complete(st_pass) is True
    assert t6.stop_condition(st_pass) is True

    ms = extract_task_milestones(
        "freeplay_red_science_auto",
        {
            "metrics": {"production_stats": st_pass["production_stats"], "final_inventory": {}},
            "final_state": st_pass,
            "steps": [
                {"action": {"cmd": "set_recipe", "unit_number": 7, "recipe": "automation-science-pack"}, "action_result": {"ok": True}},
            ],
        },
    )
    for req_m in (
        "researched_automation",
        "crafted_assembling_machine_1",
        "placed_assembling_machine_1",
        "set_assembler_red_science",
        "placed_inserter",
        "automated_red_science_line_active",
    ):
        assert req_m in ms


def test_e2e_phase7_mine_obstructed_avoidance_and_bulk_ops() -> None:
    """Live headless Factorio 2.1.25 verification: mine_nearest skips tiles obstructed by placed buildings."""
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

        # 1. Bulk mine 15 stone in a single step
        st, info = env.step({"cmd": "mine_nearest", "resource_name": "stone", "count": 15})
        assert info["action_result"]["ok"] is True
        assert st["agent"]["inventory"].get("stone", 0) >= 15

        # 2. Craft 2 stone-furnaces and place one directly ON TOP of the nearest stone tile
        st, info = env.step({"cmd": "craft", "recipe": "stone-furnace", "count": 2, "max_ticks": 1800})
        assert info["action_result"]["ok"] is True
        stone_patch = next(r for r in st["nearby_resources"] if r["name"] == "stone")
        sx, sy = stone_patch["nearest"]["x"], stone_patch["nearest"]["y"]
        st, info = env.step({"cmd": "walk_to", "x": sx, "y": sy, "radius": 4.0, "max_ticks": 1800})
        assert info["action_result"]["ok"] is True
        st, info = env.step(
            {
                "cmd": "place_entity",
                "item": "stone-furnace",
                "x": sx,
                "y": sy,
                "direction": "north",
                "find_non_colliding": True,
                "search_radius": 4,
            }
        )
        assert info["action_result"]["ok"] is True

        # 3. Now stand right next to the placed furnace on the stone patch and call mine_nearest stone x10.
        # Previously this failed with `mining_target_obstructed`; Phase 7 must skip obstructed tiles cleanly!
        st, info = env.step({"cmd": "mine_nearest", "resource_name": "stone", "count": 10})
        assert info["action_result"]["ok"] is True, info["action_result"]
        assert info["action_result"].get("reason") != "mining_target_obstructed"
        assert st["agent"]["inventory"].get("stone", 0) >= 15
        # Verify hand-crafted stone-furnace was recorded into item production statistics (LuaPlayer parity)
        assert st["production_stats"]["produced"].get("stone-furnace", 0) >= 2


def test_e2e_phase7_npc_handcraft_trigger_tech_parity() -> None:
    """Verify headless NPC hand-crafting `lab` unlocks `automation-science-pack` once prerequisites are met."""
    cfg = FactorioEnvConfig(
        mode="freeplay",
        seed=12345,
        starting_items="none",
        enable_recycler=False,
        pause_when_idle=True,
        game_speed=4.0,
    )
    with FactorioEnv(cfg) as env:
        env.reset()
        # Simulate prerequisites already satisfied + lab ingredients in inventory (test-only RCON setup)
        setup_lua = (
            '/silent-command local f=game.forces.player; '
            'f.technologies["steam-power"].researched=true; '
            'f.technologies["electronics"].researched=true; '
            'local c=game.surfaces[1].find_entities_filtered{type="character"}[1]; '
            'c.insert{name="electronic-circuit",count=10}; '
            'c.insert{name="iron-gear-wheel",count=10}; '
            'c.insert{name="transport-belt",count=4}'
        )
        assert env._rcon is not None
        env._rcon.command(setup_lua)
        env._rcon.command(setup_lua)

        st, info = env.step({"cmd": "craft", "recipe": "lab", "count": 1, "max_ticks": 1800})
        assert info["action_result"]["ok"] is True
        assert st["agent"]["inventory"].get("lab", 0) == 1
        tech_by_name = {t["name"]: t for t in st.get("tech_tree", [])}
        assert tech_by_name["automation-science-pack"]["researched"] is True
        assert "automation-science-pack" in (st.get("available_recipes") or [])
        # Advance 1 tick to confirm item_production_statistics recorded lab
        st2, _ = env.step({"cmd": "wait_ticks", "ticks": 2})
        assert st2["production_stats"]["produced"].get("lab", 0) >= 1
