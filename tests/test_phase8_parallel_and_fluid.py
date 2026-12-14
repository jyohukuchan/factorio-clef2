"""Phase 8 unit & live-Factorio 2.1.25 tests: parallel ab_bench, self-collision step-aside, fluidbox/electric diagnostics, and distant water scan."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from factorio_clef2.ab_bench import (
    ABVariantSpec,
    build_task_spec,
    parse_args,
    run_parallel_benchmark,
)
from factorio_clef2.candidates import CandidateActionGenerator
from factorio_clef2.env import FactorioEnv, FactorioEnvConfig
from factorio_clef2.factorio_recipes import (
    check_grid_overlap,
    is_entity_in_pole_supply,
    offshore_pump_output_tile,
    steam_power_layout,
    steam_power_piped_layout,
)
from factorio_clef2.mock_server import MockSystemOneServer
from factorio_clef2.workspace import AIWorkspace


def test_phase8_parallel_cli_args_and_matrix_parsing() -> None:
    ns_default = parse_args(["--task", "freeplay_steam_lab"])
    assert ns_default.parallel == 1
    assert ns_default.tasks is None
    assert ns_default.seeds is None
    assert ns_default.render_replays_dir is None
    assert ns_default.render_mp4 is False

    ns_par = parse_args(
        [
            "--tasks",
            "freeplay_steam_lab,freeplay_red_science_auto",
            "--seeds",
            "12345,99999",
            "--parallel",
            "4",
            "--render-replays-dir",
            "out_replays",
            "--render-mp4",
        ]
    )
    assert ns_par.parallel == 4
    assert ns_par.tasks == "freeplay_steam_lab,freeplay_red_science_auto"
    assert ns_par.seeds == "12345,99999"
    assert ns_par.render_replays_dir == "out_replays"
    assert ns_par.render_mp4 is True

    with pytest.raises(SystemExit):
        parse_args(["--parallel", "0"])


def test_phase8_steam_piped_geometry_and_candidates(tmp_path: Path) -> None:
    # 1. Verify offshore_pump_output_tile for all 4 cardinal directions
    assert offshore_pump_output_tile(-43.5, 26.5, "west") == (-42.5, 26.5)
    assert offshore_pump_output_tile(44.5, 12.5, "east") == (43.5, 12.5)
    assert offshore_pump_output_tile(10.5, -20.5, "north") == (10.5, -19.5)
    assert offshore_pump_output_tile(10.5, 20.5, "south") == (10.5, 19.5)

    # 2. pipe_run=0 matches steam_power_layout identically with empty pipes
    for d in ("west", "east", "north", "south"):
        base = steam_power_layout(10.5, 20.5, d)
        piped0 = steam_power_piped_layout(10.5, 20.5, d, pipe_run=0)
        assert piped0["pipes"] == []
        for k in ("offshore-pump", "boiler", "steam-engine", "small-electric-pole", "lab"):
            assert piped0[k] == base[k]

        piped2 = steam_power_piped_layout(10.5, 20.5, d, pipe_run=2)
        assert len(piped2["pipes"]) == 2
        placements = [
            {"name": "offshore-pump", **piped2["offshore-pump"]},
            *[{"name": "pipe", **p} for p in piped2["pipes"]],
            {"name": "boiler", **piped2["boiler"]},
            {"name": "steam-engine", **piped2["steam-engine"]},
            {"name": "small-electric-pole", **piped2["small-electric-pole"]},
            {"name": "lab", **piped2["lab"]},
        ]
        assert check_grid_overlap(placements) == []
        pole = piped2["small-electric-pole"]
        assert is_entity_in_pole_supply(
            pole["x"], pole["y"], piped2["lab"]["x"], piped2["lab"]["y"], entity_name="lab"
        )

    # 3. Verify run_python sandbox pre-binds offshore_pump_output_tile & steam_power_piped_layout
    ws = AIWorkspace(root_dir=tmp_path / "ws")
    res = ws.run_python(
        "print(offshore_pump_output_tile(-43.5, 26.5, 'west'))\n"
        "p = steam_power_piped_layout(-43.5, 26.5, 'west', pipe_run=2)\n"
        "print(len(p['pipes']), p['boiler']['x'], p['boiler']['y'])\n"
    )
    assert res.ok, res.stderr
    lines = [ln.strip() for ln in res.stdout.strip().splitlines()]
    assert lines[0] == "(-42.5, 26.5)"
    assert lines[1] == "2 -39.5 26.0"

    # 4. Candidate generator: pipe output placement, fluid diagnostic tag, pole dedup, shoreline walk with boiler
    gen = CandidateActionGenerator(max_candidates=24)
    st_pipe = {
        "tick": 500,
        "surface": "nauvis",
        "scenario_info": {"level_name": "freeplay"},
        "agent": {
            "position": {"x": -41.0, "y": 25.0},
            "reach_distance": 10.0,
            "build_distance": 10.0,
            "inventory": {"pipe": 4, "steam-engine": 1, "small-electric-pole": 2},
        },
        "nearby_resources": [],
        "nearby_entities": [
            {
                "unit_number": 1,
                "name": "offshore-pump",
                "type": "offshore-pump",
                "position": {"x": -43.5, "y": 26.5},
                "direction": "west",
                "distance": 2.9,
                "fluids": {"water": {"amount": 99.9, "temperature": 15.0}},
            },
            {
                "unit_number": 2,
                "name": "boiler",
                "type": "boiler",
                "position": {"x": -41.5, "y": 26.0},
                "direction": "north",
                "distance": 1.1,
                "fluids": {"water": {"amount": 200.0, "temperature": 15.0}},
            },
            {
                "unit_number": 3,
                "name": "steam-engine",
                "type": "generator",
                "position": {"x": -41.5, "y": 22.5},
                "direction": "north",
                "distance": 2.5,
                "electric_network_id": 1,
                "electric_connected": True,
            },
            {
                "unit_number": 4,
                "name": "lab",
                "type": "lab",
                "position": {"x": -37.5, "y": 22.5},
                "direction": "north",
                "distance": 4.3,
                "electric_network_id": 1,
                "electric_connected": True,
            },
        ],
        "production_stats": {"produced": {}, "consumed": {}},
        "research": {"current": None, "progress": 0.0},
    }
    cset = gen.generate(st_pipe)
    # Pipe candidate placed at offshore-pump output (-42.5, 26.5)
    assert any(
        c.action["cmd"] == "place_entity"
        and c.action["item"] == "pipe"
        and c.action["x"] == -42.5
        and c.action["y"] == 26.5
        for c in cset.candidates
    )
    # Steam-engine is already placed at (-41.5, 22.5), so no duplicate aligned steam-engine candidate
    assert not any(
        "aligned to boiler" in c.description for c in cset.candidates
    )
    # Engine & lab already share electric_network_id=1 -> no redundant "connecting steam-engine and lab" pole
    assert not any(
        "connecting steam-engine and lab" in c.description for c in cset.candidates
    )

    # Holding boiler far from water with no nearby pump -> offers walk_to shoreline
    st_walk = {
        "tick": 500,
        "surface": "nauvis",
        "scenario_info": {"level_name": "freeplay"},
        "agent": {
            "position": {"x": 15.0, "y": -60.0},
            "reach_distance": 10.0,
            "build_distance": 10.0,
            "inventory": {"boiler": 1},
        },
        "nearby_resources": [],
        "nearby_entities": [],
        "nearby_water": {
            "nearest": {"x": -44.5, "y": 25.5},
            "distance": 104.2,
            "shoreline_spots": [{"x": -43.5, "y": 26.5, "direction": "west", "distance": 104.5}],
        },
        "production_stats": {"produced": {}, "consumed": {}},
        "research": {"current": None, "progress": 0.0},
    }
    cwalk = gen.generate(st_walk)
    assert any(
        c.action["cmd"] == "walk_to" and c.action["x"] == -43.5 and c.action["y"] == 26.5
        for c in cwalk.candidates
    )


def test_e2e_phase8_parallel_ab_bench(tmp_path: Path) -> None:
    """Run 2 concurrent FactorioEnv episodes via run_parallel_benchmark(parallel=2) with independent ports & outputs."""
    traj_dir = tmp_path / "trajs"
    replay_dir = tmp_path / "replays"
    out_json = tmp_path / "summary.json"
    out_md = tmp_path / "summary.md"

    with MockSystemOneServer() as mock_srv:
        t1 = build_task_spec("freeplay_smelt", seed=12345, max_steps=6, game_speed=4.0)
        t2 = build_task_spec("freeplay_smelt", seed=99999, max_steps=6, game_speed=4.0)
        v1 = ABVariantSpec(
            label="mock_s1",
            policy_type="clef2_system1",
            formatter_type="compact_json",
            memory_type="summary_scratchpad",
            base_url=mock_srv.base_url,
            systemone_base_url=mock_srv.base_url,
        )
        v2 = ABVariantSpec(
            label="mock_s1",
            policy_type="clef2_system1",
            formatter_type="compact_json",
            memory_type="summary_scratchpad",
            base_url=mock_srv.base_url,
            systemone_base_url=mock_srv.base_url,
        )
        report = run_parallel_benchmark(
            [(t1, v1), (t2, v2)],
            parallel=2,
            save_trajectories_dir=traj_dir,
            render_replays_dir=replay_dir,
            render_mp4=False,
            out_json=out_json,
            out_md=out_md,
        )

    assert report["parallel_workers"] == 2
    assert len(report["results"]) == 2
    assert report["results"][0]["seed"] == 12345
    assert report["results"][1]["seed"] == 99999
    assert report["results"][0]["steps_executed"] > 0
    assert report["results"][1]["steps_executed"] > 0

    for seed in (12345, 99999):
        tpath = traj_dir / f"freeplay_smelt_seed{seed}_mock_s1.json"
        hpath = replay_dir / f"freeplay_smelt_seed{seed}_mock_s1.html"
        assert tpath.is_file()
        assert hpath.is_file()
        tdata = json.loads(tpath.read_text(encoding="utf-8"))
        assert tdata["harness_config"]["environment"]["seed"] == seed
        assert "<canvas" in hpath.read_text(encoding="utf-8")

    saved_summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved_summary["parallel_workers"] == 2
    assert out_md.is_file()
    assert "| Task | Seed |" in out_md.read_text(encoding="utf-8")


def test_e2e_phase8_place_entity_self_collision_step_aside() -> None:
    """Verify place_entity auto-steps aside via walking when ONLY the character blocks, and still fails on real obstacles."""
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
        assert env._rcon is not None
        setup_lua = (
            '/silent-command local c=game.surfaces[1].find_entities_filtered{type="character"}[1]; '
            'c.insert{name="stone-furnace",count=2}; c.insert{name="steam-engine",count=1}'
        )
        env._rcon.command(setup_lua)
        env._rcon.command(setup_lua)
        st = env.get_state()
        p0 = dict(st["agent"]["position"])

        # 1. Place stone-furnace directly on character's own standing tile with find_non_colliding=False
        # -> must walk off footprint and succeed at exact coordinate!
        st, info = env.step(
            {
                "cmd": "place_entity",
                "item": "stone-furnace",
                "x": round(p0["x"], 2),
                "y": round(p0["y"], 2),
                "direction": "north",
                "find_non_colliding": False,
            }
        )
        res = info["action_result"]
        assert res["ok"] is True, res
        details = res.get("details") or {}
        assert details.get("stepped_aside") is True
        assert res.get("elapsed_ticks", 0) > 0
        p1 = st["agent"]["position"]
        assert (p1["x"] - p0["x"]) ** 2 + (p1["y"] - p0["y"]) ** 2 >= 0.5
        placed_pos = details["position"]

        # 2. Attempting to place a 2nd stone-furnace on top of the 1st stone-furnace (real obstacle!)
        # -> MUST still fail with cannot_place_entity (non-cheating)!
        st, info2 = env.step(
            {
                "cmd": "place_entity",
                "item": "stone-furnace",
                "x": placed_pos["x"],
                "y": placed_pos["y"],
                "direction": "north",
                "find_non_colliding": False,
            }
        )
        assert info2["action_result"]["ok"] is False
        assert info2["action_result"]["reason"] == "cannot_place_entity"

        # 3. Walk to open spot, then place 3x5 steam-engine directly on character's position
        st, info_w = env.step({"cmd": "walk_to", "x": 8.0, "y": 8.0, "radius": 0.5, "max_ticks": 600})
        assert info_w["action_result"]["ok"] is True
        p2 = dict(st["agent"]["position"])
        st, info3 = env.step(
            {
                "cmd": "place_entity",
                "item": "steam-engine",
                "x": round(p2["x"], 2),
                "y": round(p2["y"], 2),
                "direction": "north",
                "find_non_colliding": False,
            }
        )
        res3 = info3["action_result"]
        assert res3["ok"] is True, res3
        assert (res3.get("details") or {}).get("stepped_aside") is True


def test_e2e_phase8_fluidbox_electric_diag_and_distant_water() -> None:
    """Verify obs.lua fluidbox (water/steam amount+temp), electric diagnostics, and distant water scan."""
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
        assert env._rcon is not None

        # 1. Verify nearby_water remains visible even when character is at distant ore patch (15, -63) (>100 tiles away)
        st, info = env.step({"cmd": "walk_to", "x": 15.0, "y": -63.0, "radius": 3.0, "max_ticks": 2400})
        assert info["action_result"]["ok"] is True
        water_far = st.get("nearby_water")
        assert isinstance(water_far, dict), "Water lost after walking to distant ore patch!"
        assert len(water_far.get("shoreline_spots") or []) >= 1
        assert water_far["shoreline_spots"][0]["direction"] in {"north", "east", "south", "west"}

        # 2. Build full shoreline steam power chain + unwatered inland boiler + pipe via test-only RCON setup
        setup_lua = (
            '/silent-command '
            'local s=game.surfaces[1]; local f=game.forces.player; '
            'local c=s.find_entities_filtered{type="character"}[1]; '
            'c.teleport({x=-39.0, y=24.0}); '
            'local dry_b=s.create_entity{name="boiler", position={x=-32.5,y=28.0}, direction=defines.direction.north, force=f}; '
            'local pump=s.create_entity{name="offshore-pump", position={x=-43.5,y=26.5}, direction=defines.direction.west, force=f}; '
            'local boiler=s.create_entity{name="boiler", position={x=-41.5,y=26.0}, direction=defines.direction.north, force=f}; '
            'local pipe=s.create_entity{name="pipe", position={x=-39.5,y=26.5}, force=f}; '
            'local engine=s.create_entity{name="steam-engine", position={x=-41.5,y=22.5}, direction=defines.direction.north, force=f}; '
            'local pole=s.create_entity{name="small-electric-pole", position={x=-39.5,y=22.5}, force=f}; '
            'local lab=s.create_entity{name="lab", position={x=-37.5,y=22.5}, force=f}; '
            'if boiler then boiler.get_fuel_inventory().insert{name="coal", count=5} end; '
            'if lab then lab.get_inventory(defines.inventory.lab_input).insert{name="automation-science-pack", count=2} end; '
            'f.technologies["steam-power"].researched=true; '
            'f.technologies["electronics"].researched=true; '
            'f.technologies["automation-science-pack"].researched=true; '
            'f.add_research("automation")'
        )
        env._rcon.command(setup_lua)
        env._rcon.command(setup_lua)

        st, _ = env.step({"cmd": "wait_ticks", "ticks": 60})
        ents = st["nearby_entities"]

        pump_ent = next(e for e in ents if e["name"] == "offshore-pump")
        assert pump_ent["fluids"]["water"]["amount"] > 0
        assert pump_ent["fluids"]["water"]["temperature"] == pytest.approx(15.0, abs=0.5)

        boilers = [e for e in ents if e["name"] == "boiler"]
        wet_boiler = next(b for b in boilers if abs(b["position"]["x"] - (-41.5)) < 1.0)
        dry_boiler = next(b for b in boilers if abs(b["position"]["x"] - (-32.5)) < 1.0)
        assert wet_boiler["fluids"]["water"]["amount"] > 0
        assert wet_boiler["fluids"]["steam"]["amount"] > 0
        assert wet_boiler["fluids"]["steam"]["temperature"] == pytest.approx(165.0, abs=1.0)
        assert dry_boiler["fluids"] == {}

        pipe_ent = next(e for e in ents if e["name"] == "pipe")
        assert pipe_ent["fluids"]["water"]["amount"] > 0

        engine_ent = next(e for e in ents if e["name"] == "steam-engine")
        assert engine_ent["fluids"]["steam"]["amount"] > 0
        assert engine_ent["fluids"]["steam"]["temperature"] == pytest.approx(165.0, abs=1.0)
        assert engine_ent["electric_connected"] is True
        assert engine_ent["electric_network_id"] is not None
        assert engine_ent["power_output_kw"] > 0.0
        assert engine_ent["max_power_output_kw"] == pytest.approx(900.0, abs=1.0)

        lab_ent = next(e for e in ents if e["name"] == "lab")
        assert lab_ent["electric_connected"] is True
        assert lab_ent["electric_network_id"] == engine_ent["electric_network_id"]
        assert lab_ent["status"] == "working"
        assert float(st["research"]["progress"]) > 0.0
