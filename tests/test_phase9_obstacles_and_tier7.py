"""Phase 9 unit & live-Factorio 2.1.25 tests: non-cheating natural obstacle clearing and Tier 7 green science."""

from __future__ import annotations

from typing import Any

from factorio_clef2.ab_bench import (
    build_task_spec,
    extract_task_milestones,
    is_green_science_auto_complete,
    parse_args,
)
from factorio_clef2.candidates import CandidateActionGenerator
from factorio_clef2.env import FactorioEnv, FactorioEnvConfig
from factorio_clef2.factorio_recipes import (
    RECIPES,
    SCIENCE_TECHNOLOGIES,
    can_poles_connect,
    check_grid_overlap,
    green_science_auto_layout,
    green_science_material_budget,
    inserter_positions,
    is_entity_in_pole_supply,
    is_point_in_entity,
    unlock_requirements,
)
from factorio_clef2.runner import (
    DefaultActionInterface,
    OpenAIChatPolicy,
    parse_candidate_selection_response,
)
from factorio_clef2.workspace import AIWorkspace


def _make_state(
    *,
    pos: tuple[float, float] = (0.0, 0.0),
    inventory: dict[str, int] | None = None,
    entities: list[dict[str, Any]] | None = None,
    resources: list[dict[str, Any]] | None = None,
    available_recipes: list[str] | None = None,
    tech_tree: list[dict[str, Any]] | None = None,
    available_technologies: list[str] | None = None,
    research: dict[str, Any] | None = None,
    produced: dict[str, int] | None = None,
    nearby_water: dict[str, Any] | None = None,
    nearby_wood: dict[str, Any] | None = None,
    last_action_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    st: dict[str, Any] = {
        "ok": True,
        "tick": 1000,
        "surface": "nauvis",
        "agent": {
            "position": {"x": pos[0], "y": pos[1]},
            "inventory": dict(inventory or {}),
            "reach_distance": 10.0,
            "build_distance": 10.0,
        },
        "nearby_entities": list(entities or []),
        "nearby_resources": list(resources or []),
        "production_stats": {"produced": dict(produced or {}), "consumed": {}},
        "research": dict(research or {"current": None, "progress": 0.0}),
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
    if last_action_result is not None:
        st["last_action_result"] = dict(last_action_result)
    return st


def test_phase9_tier7_recipe_layout_and_workspace_helpers() -> None:
    # Vanilla Factorio 2.1.25 recipes & tech tree facts
    assert RECIPES["logistic-science-pack"]["ingredients"] == {"inserter": 1, "transport-belt": 1}
    assert RECIPES["logistic-science-pack"]["output"] == 1
    assert RECIPES["transport-belt"]["ingredients"] == {"iron-plate": 1, "iron-gear-wheel": 1}
    assert RECIPES["transport-belt"]["output"] == 2
    assert RECIPES["inserter"]["ingredients"] == {
        "electronic-circuit": 1,
        "iron-gear-wheel": 1,
        "iron-plate": 1,
    }

    lsp_tech = SCIENCE_TECHNOLOGIES["logistic-science-pack"]
    assert lsp_tech["prerequisites"] == ["automation-science-pack"]
    assert lsp_tech["unit"]["count"] == 75
    assert lsp_tech["unit"]["time_s"] == 5.0
    assert lsp_tech["unit"]["ingredients"] == {"automation-science-pack": 1}

    for gtech in ("landfill", "circuit-network", "toolbelt"):
        assert SCIENCE_TECHNOLOGIES[gtech]["prerequisites"] == ["logistic-science-pack"]
        assert SCIENCE_TECHNOLOGIES[gtech]["unit"]["ingredients"] == {
            "automation-science-pack": 1,
            "logistic-science-pack": 1,
        }

    chain = [c["technology"] for c in unlock_requirements("logistic-science-pack")]
    assert chain[-1] == "logistic-science-pack"
    assert "automation-science-pack" in chain

    # Verify green_science_auto_layout has zero overlap, full electric coverage, and valid inserter alignment
    for side in ("north", "east", "south", "west"):
        lay = green_science_auto_layout(10.0, 20.0, side=side)
        placements = [
            {"name": "lab", "x": lay["lab"]["x"], "y": lay["lab"]["y"]},
            {"name": "inserter", "x": lay["green_to_lab_inserter"]["x"], "y": lay["green_to_lab_inserter"]["y"]},
            {"name": "assembling-machine-1", "x": lay["green_assembler"]["x"], "y": lay["green_assembler"]["y"]},
            {"name": "inserter", "x": lay["belt_to_green_inserter"]["x"], "y": lay["belt_to_green_inserter"]["y"]},
            {"name": "assembling-machine-1", "x": lay["belt_assembler"]["x"], "y": lay["belt_assembler"]["y"]},
            {"name": "inserter", "x": lay["belt_input_inserter"]["x"], "y": lay["belt_input_inserter"]["y"]},
            {"name": "wooden-chest", "x": lay["belt_input_chest"]["x"], "y": lay["belt_input_chest"]["y"]},
            {"name": "inserter", "x": lay["inserter_to_green_inserter"]["x"], "y": lay["inserter_to_green_inserter"]["y"]},
            {"name": "assembling-machine-1", "x": lay["inserter_assembler"]["x"], "y": lay["inserter_assembler"]["y"]},
            {"name": "small-electric-pole", "x": lay["pole_1"]["x"], "y": lay["pole_1"]["y"]},
            {"name": "small-electric-pole", "x": lay["pole_2"]["x"], "y": lay["pole_2"]["y"]},
        ]
        assert check_grid_overlap(placements) == [], f"Overlap detected for side={side}"

        p1, p2 = lay["pole_1"], lay["pole_2"]
        assert can_poles_connect(p1["x"], p1["y"], p2["x"], p2["y"])
        for ent_key, ename in (
            ("lab", "lab"),
            ("green_to_lab_inserter", "inserter"),
            ("green_assembler", "assembling-machine-1"),
            ("belt_to_green_inserter", "inserter"),
            ("belt_assembler", "assembling-machine-1"),
            ("belt_input_inserter", "inserter"),
            ("inserter_to_green_inserter", "inserter"),
            ("inserter_assembler", "assembling-machine-1"),
        ):
            e = lay[ent_key]
            powered = is_entity_in_pole_supply(p1["x"], p1["y"], e["x"], e["y"], entity_name=ename) or (
                is_entity_in_pole_supply(p2["x"], p2["y"], e["x"], e["y"], entity_name=ename)
            )
            assert powered, f"{ent_key} not powered for side={side}"

        # Verify inserter pickup/drop alignment
        for ins_key, src_key, src_name, dst_key, dst_name in (
            ("green_to_lab_inserter", "green_assembler", "assembling-machine-1", "lab", "lab"),
            ("belt_to_green_inserter", "belt_assembler", "assembling-machine-1", "green_assembler", "assembling-machine-1"),
            ("inserter_to_green_inserter", "inserter_assembler", "assembling-machine-1", "green_assembler", "assembling-machine-1"),
            ("belt_input_inserter", "belt_input_chest", "wooden-chest", "belt_assembler", "assembling-machine-1"),
        ):
            ins = lay[ins_key]
            pts = inserter_positions(ins["x"], ins["y"], ins["direction"])
            assert is_point_in_entity(
                pts["pickup"][0], pts["pickup"][1], lay[src_key]["x"], lay[src_key]["y"], entity_name=src_name
            )
            assert is_point_in_entity(
                pts["drop"][0], pts["drop"][1], lay[dst_key]["x"], lay[dst_key]["y"], entity_name=dst_name
            )

    budget = green_science_material_budget(10)
    assert budget["red_science_packs_total"] == 95
    assert budget["green_science_packs"] == 10
    assert budget["intermediates"]["transport-belt"] == 10
    assert budget["intermediates"]["inserter"] == 10
    assert "landfill" in budget["immediate_green_techs"]

    # Verify AIWorkspace sandbox pre-binds green_science_auto_layout and green_science_material_budget
    ws = AIWorkspace()
    try:
        res = ws.run_python(
            "lay = green_science_auto_layout(0, 0, side='south')\n"
            "b = green_science_material_budget(5)\n"
            "print(lay['green_assembler']['recipe'], b['green_science_packs'])\n"
        )
        assert res.ok, res.stderr
        assert "logistic-science-pack 5" in res.stdout
    finally:
        ws.close()


def test_phase9_clear_obstacles_candidates_parsing_and_retry_unblock() -> None:
    st_blocked = _make_state(
        pos=(-28.0, 40.0),
        inventory={"steam-engine": 1, "coal": 5},
        entities=[
            {"unit_number": 10, "name": "offshore-pump", "type": "offshore-pump", "position": {"x": -30.5, "y": 41.5}, "direction": "west", "distance": 2.9},
            {"unit_number": 11, "name": "boiler", "type": "boiler", "position": {"x": -28.5, "y": 41.0}, "direction": "north", "distance": 1.1},
        ],
        nearby_wood={"nearest": {"x": -28.0, "y": 37.5}, "distance": 2.5, "tree_count": 6},
        last_action_result={
            "ok": False,
            "action_type": "place_entity",
            "reason": "cannot_place_entity",
            "details": {
                "entity": "steam-engine",
                "position": {"x": -28.5, "y": 37.5},
                "direction": "north",
                "blocking_entities": ["tree-08", "tree-08"],
                "blocking_obstacles": [
                    {"name": "tree-08", "type": "tree", "position": {"x": -28.0, "y": 37.5}}
                ],
                "tile": "grass-1",
            },
        },
    )

    gen = CandidateActionGenerator(max_candidates=24)
    cset = gen.generate(st_blocked)
    clear_cands = [c for c in cset.candidates if c.action.get("cmd") == "clear_obstacles"]
    assert clear_cands, "Expected clear_obstacles candidate when trees block placement"
    assert clear_cands[0].action["x"] == -28.5
    assert clear_cands[0].action["y"] == 37.5

    # Validate direct clear_obstacles parsing & validation
    idx, parsed_act, note = parse_candidate_selection_response(
        '{"cmd":"clear_obstacles","x":-28.5,"y":37.5,"radius":4.0,"max_count":6,"plan_note":"clear shoreline trees"}',
        cset,
    )
    assert idx >= 0
    assert parsed_act["cmd"] == "clear_obstacles"
    assert parsed_act["max_count"] == 6
    assert note == "clear shoreline trees"
    validated = DefaultActionInterface().validate_action(parsed_act)
    assert validated["cmd"] == "clear_obstacles"

    # Feedback mentions natural obstacles & clear_obstacles
    _excl, blocked_coords, feedback = OpenAIChatPolicy._extract_recent_failed_places(st_blocked, [])
    assert ("steam-engine", -28.5, 37.5) in blocked_coords
    assert feedback is not None and "clear_obstacles" in feedback

    # After clear_obstacles succeeds in history, previously blocked coordinate is unblocked for retry!
    history_after_clear = [
        {
            "action": {"cmd": "place_entity", "item": "steam-engine", "x": -28.5, "y": 37.5, "direction": "north"},
            "action_result": {
                "ok": False,
                "reason": "cannot_place_entity",
                "details": {"entity": "steam-engine", "position": {"x": -28.5, "y": 37.5}},
            },
        },
        {
            "action": {"cmd": "clear_obstacles", "x": -28.5, "y": 37.5, "radius": 4.5, "max_count": 8},
            "action_result": {"ok": True, "details": {"cleared": 3, "gained": {"wood": 12}}},
        },
    ]
    st_after_clear = _make_state(
        pos=(-28.0, 40.0),
        inventory={"steam-engine": 1, "wood": 12},
        last_action_result={"ok": True, "action_type": "clear_obstacles", "details": {"cleared": 3}},
    )
    excl2, blocked2, fb2 = OpenAIChatPolicy._extract_recent_failed_places(st_after_clear, history_after_clear)
    assert excl2 == []
    assert blocked2 == []
    assert fb2 is None


def test_phase9_tier7_goal_predicate_milestones_and_cli_preset() -> None:
    spec = build_task_spec("freeplay_green_science_auto", seed=99999)
    assert spec.name == "freeplay_green_science_auto"
    assert spec.max_steps == 280
    assert spec.stall_patience == 30

    ns = parse_args(["--task", "freeplay_green_science_auto"])
    assert ns.max_steps == 280
    assert ns.stall_patience == 30

    # Construct a valid powered green-science automation cell from green_science_auto_layout
    lay = green_science_auto_layout(10.0, 10.0, side="south")
    base_entities: list[dict[str, Any]] = [
        {"unit_number": 1, "name": "offshore-pump", "type": "offshore-pump", "position": {"x": 2.0, "y": 14.0}},
        {"unit_number": 2, "name": "boiler", "type": "boiler", "position": {"x": 4.0, "y": 13.5}, "status": "working", "fuel_count": 10},
        {"unit_number": 3, "name": "steam-engine", "type": "generator", "position": {"x": 4.0, "y": 10.0}, "electric_network_id": 1, "power_output_kw": 210.0},
        {"unit_number": 4, "name": "small-electric-pole", "type": "electric-pole", "position": {"x": 7.0, "y": 10.0}, "electric_network_id": 1},
        {
            "unit_number": 5,
            "name": "lab",
            "type": "lab",
            "position": {"x": lay["lab"]["x"], "y": lay["lab"]["y"]},
            "electric_network_id": 1,
            "status": "working",
            "inventories": {"input": {"automation-science-pack": 5, "logistic-science-pack": 5}},
        },
        {
            "unit_number": 6,
            "name": "assembling-machine-1",
            "type": "assembling-machine",
            "position": {"x": lay["green_assembler"]["x"], "y": lay["green_assembler"]["y"]},
            "electric_network_id": 1,
            "status": "working",
            "recipe": "logistic-science-pack",
            "inventories": {"input": {"inserter": 2, "transport-belt": 2}, "output": {"logistic-science-pack": 1}},
        },
        {
            "unit_number": 7,
            "name": "assembling-machine-1",
            "type": "assembling-machine",
            "position": {"x": lay["belt_assembler"]["x"], "y": lay["belt_assembler"]["y"]},
            "electric_network_id": 1,
            "status": "working",
            "recipe": "transport-belt",
            "inventories": {"input": {"iron-plate": 5, "iron-gear-wheel": 5}},
        },
        {
            "unit_number": 8,
            "name": "inserter",
            "type": "inserter",
            "position": {"x": lay["green_to_lab_inserter"]["x"], "y": lay["green_to_lab_inserter"]["y"]},
            "direction": lay["green_to_lab_inserter"]["direction"],
            "electric_network_id": 1,
            "pickup_target_unit_number": 6,
            "drop_target_unit_number": 5,
        },
        {
            "unit_number": 9,
            "name": "inserter",
            "type": "inserter",
            "position": {"x": lay["belt_to_green_inserter"]["x"], "y": lay["belt_to_green_inserter"]["y"]},
            "direction": lay["belt_to_green_inserter"]["direction"],
            "electric_network_id": 1,
            "pickup_target_unit_number": 7,
            "drop_target_unit_number": 6,
        },
    ]
    tech_green_ready = [
        {"name": "automation", "researched": True},
        {"name": "logistic-science-pack", "researched": True},
        {
            "name": "landfill",
            "researched": False,
            "research_unit": {
                "count": 50,
                "time_s": 30,
                "ingredients": {"automation-science-pack": 1, "logistic-science-pack": 1},
            },
        },
    ]

    # Full valid state -> PASS
    st_pass = _make_state(
        entities=base_entities,
        tech_tree=tech_green_ready,
        research={"current": "landfill", "progress": 0.04},
        produced={"logistic-science-pack": 3, "automation-science-pack": 90, "iron-plate": 200, "copper-plate": 95},
    )
    assert is_green_science_auto_complete(st_pass) is True

    # Missing intermediate assembler -> FAIL
    no_inter = [e for e in base_entities if e["unit_number"] != 7]
    assert is_green_science_auto_complete(
        _make_state(entities=no_inter, tech_tree=tech_green_ready, research={"current": "landfill", "progress": 0.04})
    ) is False

    # Red-only research (`logistics`) instead of green research -> FAIL
    assert is_green_science_auto_complete(
        _make_state(entities=base_entities, tech_tree=tech_green_ready, research={"current": "logistics", "progress": 0.5})
    ) is False

    # Unpowered green assembler -> FAIL
    unpow = [dict(e, status="no_power") if e["unit_number"] == 6 else e for e in base_entities]
    assert is_green_science_auto_complete(
        _make_state(entities=unpow, tech_tree=tech_green_ready, research={"current": "landfill", "progress": 0.04})
    ) is False

    # Unconnected intermediate assembler (no inserter on unit 7) -> FAIL
    no_inter_ins = [e for e in base_entities if e["unit_number"] != 9]
    assert is_green_science_auto_complete(
        _make_state(entities=no_inter_ins, tech_tree=tech_green_ready, research={"current": "landfill", "progress": 0.04})
    ) is False

    # Milestones extraction
    traj = {
        "metrics": {
            "production_stats": {"produced": {"iron-plate": 200, "copper-plate": 95, "logistic-science-pack": 3}},
            "final_inventory": {},
        },
        "final_state": st_pass,
        "steps": [
            {"action": {"cmd": "set_recipe", "unit_number": 6, "recipe": "logistic-science-pack"}, "action_result": {"ok": True}},
            {"action": {"cmd": "set_recipe", "unit_number": 7, "recipe": "transport-belt"}, "action_result": {"ok": True}},
            {"action": {"cmd": "start_research", "tech_name": "landfill"}, "action_result": {"ok": True}},
        ],
    }
    ms = extract_task_milestones("freeplay_green_science_auto", traj)
    for expected in (
        "researched_logistic_science_pack",
        "crafted_logistic_science_pack",
        "set_assembler_green_science",
        "set_assembler_green_intermediate",
        "inserted_green_science_into_lab",
        "started_green_science_research",
        "green_research_progress_positive",
        "automated_green_science_line_active",
    ):
        assert expected in ms, f"Missing Tier 7 milestone: {expected}"


def test_e2e_phase9_clear_obstacles_consumes_ticks_gains_wood_and_enables_placement() -> None:
    """Live Factorio 2.1.25 E2E: non-cheating tree clearing consumes real ticks, yields wood, and unblocks building."""
    cfg = FactorioEnvConfig(
        mode="freeplay",
        seed=12345,
        starting_items="scenario",  # starts with 1 stone-furnace so we can test real placement on the tree tile
        pause_when_idle=True,
        game_speed=8.0,
    )
    with FactorioEnv(cfg) as env:
        st = env.reset()
        wood_info = st.get("nearby_wood")
        assert isinstance(wood_info, dict) and "nearest" in wood_info
        tree_pos = wood_info["nearest"]
        tx, ty = float(tree_pos["x"]), float(tree_pos["y"])

        # Walk within build/reach distance of the tree
        st, winfo = env.step({"cmd": "walk_to", "x": tx, "y": ty, "radius": 4.0, "max_ticks": 1800})
        assert winfo["action_result"]["ok"] is True

        # Attempt to place stone-furnace directly on the tree (exact coords, find_non_colliding=False) -> MUST fail!
        st, pfail = env.step(
            {
                "cmd": "place_entity",
                "item": "stone-furnace",
                "x": tx,
                "y": ty,
                "direction": "north",
                "find_non_colliding": False,
            }
        )
        assert pfail["action_result"]["ok"] is False
        assert pfail["action_result"]["reason"] == "cannot_place_entity"
        fdetails = pfail["action_result"].get("details") or {}
        assert fdetails.get("blocking_obstacles"), f"Expected blocking_obstacles in details: {fdetails}"
        assert any(o.get("type") == "tree" for o in fdetails["blocking_obstacles"])

        # Clear obstacles around (tx, ty) via non-cheating walking + mining ticks
        wood_before = int((st.get("agent") or {}).get("inventory", {}).get("wood", 0))
        tick_before = int(st.get("tick", 0))
        st, cinfo = env.step(
            {"cmd": "clear_obstacles", "x": tx, "y": ty, "radius": 3.0, "max_count": 6, "max_ticks": 2400}
        )
        cres = cinfo["action_result"]
        assert cres["ok"] is True, f"clear_obstacles failed: {cres}"
        assert int(cres.get("elapsed_ticks", 0)) > 0, "Non-cheating clearing MUST consume real mining ticks"
        assert int(st.get("tick", 0)) > tick_before
        cdetails = cres.get("details") or {}
        assert int(cdetails.get("cleared", 0)) >= 1
        wood_after = int((st.get("agent") or {}).get("inventory", {}).get("wood", 0))
        assert wood_after - wood_before >= 4, f"Expected >=4 wood gained, got {wood_after - wood_before}"

        # Immediately place stone-furnace at the exact previously-blocked coordinate -> MUST succeed!
        st, pok = env.step(
            {
                "cmd": "place_entity",
                "item": "stone-furnace",
                "x": tx,
                "y": ty,
                "direction": "north",
                "find_non_colliding": False,
            }
        )
        assert pok["action_result"]["ok"] is True, f"Placement after clearing failed: {pok['action_result']}"


def test_e2e_phase9_tier7_vanilla_tech_tree_and_shoreline_metadata() -> None:
    """Live Factorio 2.1.25 E2E: verify Tier 7 tech_tree parity and shoreline openness metadata."""
    cfg = FactorioEnvConfig(
        mode="freeplay",
        seed=12345,
        starting_items="none",
        pause_when_idle=True,
        game_speed=4.0,
    )
    with FactorioEnv(cfg) as env:
        st = env.reset()
        tech_by_name = {t["name"]: t for t in (st.get("tech_tree") or [])}

        # Verify logistic-science-pack tech matches vanilla 2.1.25 & factorio_recipes.py
        assert "logistic-science-pack" in tech_by_name
        lsp = tech_by_name["logistic-science-pack"]
        assert lsp["prerequisites"] == ["automation-science-pack"]
        assert lsp["unlocks_recipes"] == ["logistic-science-pack"]
        assert lsp["research_unit"]["count"] == 75
        assert lsp["research_unit"]["time_s"] == 5
        assert lsp["research_unit"]["ingredients"] == {"automation-science-pack": 1}

        # Verify green-science target technologies match vanilla 2.1.25
        for gtech in ("landfill", "circuit-network", "toolbelt", "automation-2"):
            assert gtech in tech_by_name, f"Missing {gtech} in obs.lua tech_tree"
            ru = tech_by_name[gtech]["research_unit"]
            assert ru["ingredients"] == {"automation-science-pack": 1, "logistic-science-pack": 1}
            assert ru["count"] == SCIENCE_TECHNOLOGIES[gtech]["unit"]["count"]

        # Verify shoreline_spots include inland_obstacles & inland_open metadata
        water = st.get("nearby_water") or {}
        spots = water.get("shoreline_spots") or []
        assert spots, "Expected shoreline_spots in seed=12345"
        for sp in spots:
            assert "inland_obstacles" in sp
            assert "inland_open" in sp
