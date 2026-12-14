"""Phase 6 (A-384) unit & live-Factorio 2.1.25 tests for tech-tree obs, collision feedback, and Tier 5."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from factorio_clef2.ab_bench import (
    build_task_spec,
    extract_task_milestones,
    is_steam_lab_complete,
    parse_args,
)
from factorio_clef2.candidates import CandidateActionGenerator, max_craftable_count
from factorio_clef2.env import FactorioEnv, FactorioEnvConfig
from factorio_clef2.factorio_recipes import (
    RECIPES,
    SCIENCE_TECHNOLOGIES,
    TRIGGER_TECHNOLOGIES,
    boiler_steam_engine_center,
    steam_power_layout,
    total_raw_materials,
    unlock_requirements,
)
from factorio_clef2.runner import (
    Clef2PolicyConfig,
    DiffAndGridFormatter,
    OpenAIChatPolicy,
    compact_state_for_prompt,
)
from factorio_clef2.workspace import AIWorkspace, AIWorkspaceMemory


def _make_state(
    *,
    pos: tuple[float, float] = (-40.0, 25.0),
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
    last_action_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    st: dict[str, Any] = {
        "tick": 2400,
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
        "last_action_result": last_action_result,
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


def test_factorio21_recipes_trigger_tech_table_and_steam_layout(tmp_path: Path) -> None:
    # Factorio 2.1 offshore-pump recipe: 2 iron-gear-wheel + 3 pipe (7 iron-plate total)
    assert RECIPES["offshore-pump"]["ingredients"] == {"iron-gear-wheel": 2, "pipe": 3}
    assert total_raw_materials("offshore-pump", 1) == {"iron-ore": 7}
    assert total_raw_materials("lab", 1) == {"copper-ore": 15, "iron-ore": 36}
    assert total_raw_materials("small-electric-pole", 2) == {"copper-ore": 1, "wood": 1}

    assert set(TRIGGER_TECHNOLOGIES.keys()) == {"steam-power", "electronics", "automation-science-pack"}
    assert "automation" in SCIENCE_TECHNOLOGIES

    chain = unlock_requirements("automation-science-pack")
    assert [c["technology"] for c in chain] == ["steam-power", "electronics", "automation-science-pack"]
    assert unlock_requirements("stone-furnace") == []

    # Verify steam_power_layout across all 4 cardinal directions
    for d in ("north", "east", "south", "west"):
        lay = steam_power_layout(-43.5, 26.5, d)
        assert set(lay.keys()) == {"offshore-pump", "boiler", "steam-engine", "small-electric-pole", "lab"}
        bx, by = lay["boiler"]["x"], lay["boiler"]["y"]
        ex, ey, edir = boiler_steam_engine_center(bx, by, lay["boiler"]["direction"])
        assert (ex, ey, edir) == (lay["steam-engine"]["x"], lay["steam-engine"]["y"], lay["steam-engine"]["direction"])

    # Verify sandbox pre-binds new helpers without NameError
    ws = AIWorkspace(root_dir=tmp_path / "ws")
    res = ws.run_python(
        "print([c['technology'] for c in unlock_requirements('automation-science-pack')])\n"
        "print(steam_power_layout(-43.5, 26.5, 'west')['boiler'])\n"
        "print(TRIGGER_TECHNOLOGIES['steam-power']['research_trigger'])\n"
    )
    assert res.ok, res.stderr
    lines = [ln.strip() for ln in res.stdout.strip().splitlines()]
    assert lines[0] == "['steam-power', 'electronics', 'automation-science-pack']"
    assert "'x': -41.5" in lines[1]
    assert "'count': 50" in lines[2]


def test_candidates_respect_locked_recipes_and_support_tier5_power_lab() -> None:
    gen = CandidateActionGenerator(max_candidates=24)

    # 1. Locked recipes must NEVER appear in craft candidates
    st_locked = _make_state(
        inv={"iron-plate": 60, "copper-plate": 20, "stone": 10, "wood": 5},
        available_recipes=["stone-furnace", "iron-gear-wheel", "transport-belt", "burner-mining-drill"],
    )
    assert max_craftable_count("lab", st_locked["agent"]["inventory"], frozenset(st_locked["available_recipes"])) == 0
    c_locked = gen.generate(st_locked)
    craft_locked = {c.action["recipe"] for c in c_locked.candidates if c.action["cmd"] == "craft"}
    assert "lab" not in craft_locked
    assert "automation-science-pack" not in craft_locked
    assert "offshore-pump" not in craft_locked

    # 2. Unlocked electronics + steam-power + automation-science-pack enables crafting & wood chopping
    unlocked = [
        "stone-furnace", "iron-gear-wheel", "transport-belt", "burner-mining-drill",
        "copper-cable", "electronic-circuit", "lab", "small-electric-pole",
        "pipe", "offshore-pump", "boiler", "steam-engine", "automation-science-pack",
    ]
    st_unlocked = _make_state(
        inv={"iron-plate": 60, "copper-plate": 20, "stone": 10, "wood": 2},
        available_recipes=unlocked,
        nearby_wood={"nearest": {"x": -4.4, "y": 42.3}, "distance": 42.5, "tree_count": 100},
    )
    c_unlocked = gen.generate(st_unlocked)
    craft_unlocked = {c.action["recipe"] for c in c_unlocked.candidates if c.action["cmd"] == "craft"}
    assert "automation-science-pack" in craft_unlocked
    assert "lab" in craft_unlocked
    assert "offshore-pump" in craft_unlocked

    # 3. Shoreline offshore-pump placement & aligned boiler/steam-engine/pole/lab placement + start_research
    water = {
        "nearest": {"x": -44.5, "y": 26.5},
        "distance": 4.5,
        "tile_count": 500,
        "shoreline_spots": [{"x": -43.5, "y": 26.5, "direction": "west", "distance": 3.8}],
    }
    st_pump = _make_state(
        pos=(-41.0, 26.0),
        inv={"offshore-pump": 1},
        nearby_water=water,
        available_technologies=["automation"],
    )
    c_pump = gen.generate(st_pump)
    assert any(
        c.action["cmd"] == "place_entity"
        and c.action["item"] == "offshore-pump"
        and c.action["x"] == -43.5
        and c.action["y"] == 26.5
        and c.action["direction"] == "west"
        for c in c_pump.candidates
    )
    assert any(
        c.action["cmd"] == "start_research" and c.action["tech_name"] == "automation"
        for c in c_pump.candidates
    )

    # 4. Placed pump + boiler -> aligned steam-engine candidate
    pump_ent = {"unit_number": 50, "name": "offshore-pump", "type": "offshore-pump", "position": {"x": -43.5, "y": 26.5}, "direction": "west", "distance": 2.5}
    boiler_ent = {"unit_number": 51, "name": "boiler", "type": "boiler", "position": {"x": -41.5, "y": 26.0}, "direction": "north", "distance": 1.0, "status": "no_fuel"}
    st_eng = _make_state(
        pos=(-41.0, 24.0),
        inv={"steam-engine": 1, "coal": 5},
        entities=[pump_ent, boiler_ent],
    )
    c_eng = gen.generate(st_eng)
    assert any(
        c.action["cmd"] == "place_entity"
        and c.action["item"] == "steam-engine"
        and c.action["x"] == -41.5
        and c.action["y"] == 22.5
        and c.action["direction"] == "north"
        for c in c_eng.candidates
    )


def test_collision_feedback_and_blocked_place_suppression() -> None:
    lar = {
        "ok": False,
        "action_type": "place_entity",
        "status": "failed",
        "reason": "cannot_place_entity",
        "details": {
            "entity": "stone-furnace",
            "position": {"x": 61.0, "y": 24.0},
            "direction": "north",
            "blocking_entities": ["stone-furnace#20"],
            "tile": "dirt-3",
        },
    }
    drill = {
        "unit_number": 21,
        "name": "burner-mining-drill",
        "type": "mining-drill",
        "position": {"x": 61.0, "y": 22.0},
        "direction": "south",
        "distance": 2.0,
    }
    st = _make_state(
        pos=(59.0, 23.0),
        inv={"stone-furnace": 1},
        entities=[drill],
        last_action_result=lar,
    )
    history = [
        {
            "step": 10,
            "action": {"cmd": "place_entity", "item": "stone-furnace", "x": 61.0, "y": 24.0, "direction": "north", "find_non_colliding": False},
            "action_result": lar,
        }
    ]
    excluded, blocked, feedback = OpenAIChatPolicy._extract_recent_failed_places(st, history)
    assert len(excluded) == 1
    assert ("stone-furnace", 61.0, 24.0) in blocked
    assert feedback is not None
    assert "61.0, 24.0" in feedback
    assert "stone-furnace#20" in feedback

    # Candidate generator excludes the blocked (61.0, 24.0) slot while keeping non-blocked placement
    policy = OpenAIChatPolicy(Clef2PolicyConfig(candidate_constrained=True))
    mem = AIWorkspaceMemory()
    mem.reset(st, goal="test")
    cands = policy._generate_candidates(st, mem, history=history)
    assert not any(
        c.action["cmd"] == "place_entity"
        and c.action["item"] == "stone-furnace"
        and c.action["x"] == 61.0
        and c.action["y"] == 24.0
        for c in cands.candidates
    )
    assert any(
        c.action["cmd"] == "place_entity" and c.action["item"] == "stone-furnace"
        for c in cands.candidates
    )

    # Formatter includes TECH_TREE and WATER in prompt
    st_fmt = _make_state(
        tech_tree=[{"name": "steam-power", "researched": False, "research_trigger": {"type": "craft-item", "item": "iron-plate", "count": 50, "progress": 12}}],
        nearby_water={"nearest": {"x": -44.5, "y": 26.5}, "distance": 51.0, "shoreline_spots": []},
    )
    digest = compact_state_for_prompt(st_fmt)
    assert "tech_tree" in digest
    assert "nearby_water" in digest
    txt = DiffAndGridFormatter().format_prompt_text(st_fmt, mem, goal="tier5", step_idx=0)
    assert "TECH_TREE:" in txt
    assert "WATER:" in txt


def test_tier5_steam_lab_stop_condition_milestones_and_cli() -> None:
    t5 = build_task_spec("freeplay_steam_lab", seed=12345, max_steps=95)
    assert t5.name == "freeplay_steam_lab"
    assert t5.max_steps == 95
    args5 = parse_args(["--task", "freeplay_steam_lab", "--max-steps", "95"])
    assert args5.task == "freeplay_steam_lab"

    base_ents = [
        {"unit_number": 1, "name": "offshore-pump", "type": "offshore-pump", "position": {"x": -43.5, "y": 26.5}, "status": "working"},
        {"unit_number": 2, "name": "boiler", "type": "boiler", "position": {"x": -41.5, "y": 26.0}, "status": "working", "inventories": {"fuel": {"coal": 5}}},
        {"unit_number": 3, "name": "steam-engine", "type": "generator", "position": {"x": -41.5, "y": 22.5}, "status": "working", "electric_network_id": 1},
        {"unit_number": 4, "name": "small-electric-pole", "type": "electric-pole", "position": {"x": -39.5, "y": 22.5}, "electric_network_id": 1},
        {"unit_number": 5, "name": "lab", "type": "lab", "position": {"x": -37.5, "y": 22.5}, "status": "working", "electric_network_id": 1, "inventories": {"input": {"automation-science-pack": 2}}},
    ]

    # Missing research started -> False
    assert is_steam_lab_complete(_make_state(entities=base_ents, research={"current": None, "progress": 0.0})) is False

    # Disconnected electric networks -> False
    disconn = [dict(e) for e in base_ents]
    disconn[4]["electric_network_id"] = 2
    assert is_steam_lab_complete(_make_state(entities=disconn, research={"current": "automation", "progress": 0.05})) is False

    # Unfueled boiler -> False
    unfueled = [dict(e) for e in base_ents]
    unfueled[1] = {"unit_number": 2, "name": "boiler", "type": "boiler", "position": {"x": -41.5, "y": 26.0}, "status": "no_fuel", "inventories": {}}
    assert is_steam_lab_complete(_make_state(entities=unfueled, research={"current": "automation", "progress": 0.05})) is False

    # Full working chain + automation research progress > 0 -> True
    st_pass = _make_state(
        entities=base_ents,
        research={"current": "automation", "progress": 0.02},
        produced={"iron-plate": 95, "copper-plate": 20, "wood": 4, "lab": 1, "automation-science-pack": 2},
    )
    assert is_steam_lab_complete(st_pass) is True
    assert t5.stop_condition(st_pass) is True

    ms = extract_task_milestones(
        "freeplay_steam_lab",
        {
            "metrics": {"production_stats": st_pass["production_stats"], "final_inventory": {}},
            "final_state": st_pass,
            "steps": [
                {"action": {"cmd": "insert_item", "item": "automation-science-pack"}, "action_result": {"ok": True}},
                {"action": {"cmd": "start_research", "tech_name": "automation"}, "action_result": {"ok": True}},
            ],
        },
    )
    for req_m in (
        "unlocked_steam_power",
        "unlocked_electronics",
        "crafted_lab",
        "placed_offshore_pump",
        "fueled_boiler",
        "placed_steam_engine",
        "placed_small_electric_pole",
        "placed_lab",
        "inserted_science_into_lab",
        "started_automation_research",
        "research_progress_positive",
    ):
        assert req_m in ms


def test_e2e_phase6_obs_tech_tree_water_wood_and_collision_details() -> None:
    """Live headless Factorio 2.1.25 verification of non-cheating tech_tree, water, wood, and collision diagnostics."""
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

        # 1. Verify non-cheating tech_tree matches Factorio 2.1.25 trigger chain
        tech_by_name = {t["name"]: t for t in st.get("tech_tree", [])}
        assert "steam-power" in tech_by_name
        assert "electronics" in tech_by_name
        assert "automation-science-pack" in tech_by_name
        assert "automation" in tech_by_name

        sp = tech_by_name["steam-power"]
        assert sp["researched"] is False
        assert sp["research_trigger"]["type"] == "craft-item"
        assert sp["research_trigger"]["item"] == "iron-plate"
        assert sp["research_trigger"]["count"] == 50
        assert "offshore-pump" in sp["unlocks_recipes"]

        el = tech_by_name["electronics"]
        assert el["research_trigger"]["item"] == "copper-plate"
        assert el["research_trigger"]["count"] == 10
        assert "lab" in el["unlocks_recipes"]

        asp = tech_by_name["automation-science-pack"]
        assert asp["prerequisites"] == ["electronics", "steam-power"]
        assert asp["research_trigger"]["item"] == "lab"
        assert asp["research_trigger"]["count"] == 1
        assert "automation-science-pack" in asp["unlocks_recipes"]

        # Initially no science-pack tech is startable (automation requires automation-science-pack)
        assert st.get("available_technologies") == []

        # 2. Verify non-cheating water shoreline and wood observations on seed=12345
        water = st.get("nearby_water")
        assert isinstance(water, dict)
        assert water["distance"] < 96.0
        assert len(water["shoreline_spots"]) >= 1
        assert water["shoreline_spots"][0]["direction"] in {"north", "east", "south", "west"}

        wood = st.get("nearby_wood")
        assert isinstance(wood, dict)
        assert wood["distance"] < 96.0
        assert wood["tree_count"] >= 1

        # 3. Verify cannot_place_entity returns structured blocking_entities + tile diagnostics
        st, info = env.step({"cmd": "mine_nearest", "resource_name": "stone", "count": 5, "max_ticks": 1800})
        assert info["action_result"]["ok"] is True
        st, info = env.step({"cmd": "craft", "recipe": "stone-furnace", "count": 1, "max_ticks": 600})
        assert info["action_result"]["ok"] is True
        pos = st["agent"]["position"]
        # Try placing directly on top of the character with find_non_colliding=False & avoid_self_collision=False
        # -> must fail with structured blocker diagnostics
        st, info = env.step(
            {
                "cmd": "place_entity",
                "item": "stone-furnace",
                "x": round(pos["x"], 2),
                "y": round(pos["y"], 2),
                "direction": "north",
                "find_non_colliding": False,
                "avoid_self_collision": False,
            }
        )
        res = info["action_result"]
        assert res["ok"] is False
        assert res["reason"] == "cannot_place_entity"
        details = res.get("details") or {}
        assert "position" in details
        assert "tile" in details
        assert any("character" in str(b) for b in (details.get("blocking_entities") or []))
