"""Real Factorio 2.1.25 Headless CPU-only E2E tests for clef2_agent mod + Python harness."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from factorio_clef2 import (
    AgentRunner,
    FactorioEnv,
    FactorioEnvConfig,
    RuleBasedPolicy,
)


def _trajectory_dir(tmp_path: Path) -> Path:
    env_dir = os.environ.get("FACTORIO_TRAJECTORY_DIR")
    return Path(env_dir).expanduser() if env_dir else tmp_path


def _current_factorio_pids() -> set[str]:
    res = subprocess.run(
        ["pgrep", "-x", "factorio"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    return {line.strip() for line in res.stdout.splitlines() if line.strip()}


_BASELINE_FACTORIO_PIDS: set[str] = _current_factorio_pids()


def _assert_no_lingering_factorio() -> None:
    leaked = sorted(_current_factorio_pids() - _BASELINE_FACTORIO_PIDS)
    assert not leaked, f"Lingering factorio processes found:\n{', '.join(leaked)}"


def _build_smelting_policy() -> RuleBasedPolicy:
    """Non-cheating scripted policy: mine stone/iron/coal -> craft furnace -> place -> smelt -> collect iron-plate."""
    phase = {"stage": 0, "furnace_unit_number": None}

    def choose(state: dict[str, Any], step_idx: int, history: list[dict[str, Any]]) -> dict[str, Any] | None:
        inv = state["agent"]["inventory"]
        pos = state["agent"]["position"]
        stage = phase["stage"]

        # Stage 0: mine 5 stone to craft a stone-furnace
        if stage == 0:
            if inv.get("stone", 0) < 5:
                return {
                    "cmd": "mine_nearest",
                    "resource_name": "stone",
                    "count": 5 - inv.get("stone", 0),
                    "max_ticks": 1800,
                }
            phase["stage"] = 1
            stage = 1

        # Stage 1: mine 3 iron-ore
        if stage == 1:
            if inv.get("iron-ore", 0) < 3:
                return {
                    "cmd": "mine_nearest",
                    "resource_name": "iron-ore",
                    "count": 3 - inv.get("iron-ore", 0),
                    "max_ticks": 1800,
                }
            phase["stage"] = 2
            stage = 2

        # Stage 2: mine 2 coal for furnace fuel
        if stage == 2:
            if inv.get("coal", 0) < 2:
                return {
                    "cmd": "mine_nearest",
                    "resource_name": "coal",
                    "count": 2 - inv.get("coal", 0),
                    "max_ticks": 1800,
                }
            phase["stage"] = 3
            stage = 3

        # Stage 3: craft stone-furnace
        if stage == 3:
            if inv.get("stone-furnace", 0) < 1 and phase["furnace_unit_number"] is None:
                return {"cmd": "craft", "recipe": "stone-furnace", "count": 1, "max_ticks": 600}
            phase["stage"] = 4
            stage = 4

        # Stage 4: place stone-furnace nearby (auto find_non_colliding within build reach)
        if stage == 4:
            if phase["furnace_unit_number"] is None:
                # Check if already placed in last_action_result
                last = state.get("last_action_result") or {}
                if last.get("action_type") == "place_entity" and last.get("ok"):
                    phase["furnace_unit_number"] = last["details"]["unit_number"]
                else:
                    return {
                        "cmd": "place_entity",
                        "item": "stone-furnace",
                        "x": pos["x"] + 2.0,
                        "y": pos["y"],
                        "direction": "north",
                        "find_non_colliding": True,
                        "search_radius": 6,
                    }
            phase["stage"] = 5
            stage = 5

        un = phase["furnace_unit_number"]
        assert un is not None

        # Stage 5: insert coal (auto-routed to fuel slot)
        if stage == 5:
            phase["stage"] = 6
            return {
                "cmd": "insert_item",
                "unit_number": un,
                "item": "coal",
                "count": 2,
                "inventory_type": "auto",
            }

        # Stage 6: insert iron-ore (auto-routed to furnace_source)
        if stage == 6:
            phase["stage"] = 7
            return {
                "cmd": "insert_item",
                "unit_number": un,
                "item": "iron-ore",
                "count": 3,
                "inventory_type": "auto",
            }

        # Stage 7: wait for smelting (1 iron-plate takes 3.2s = 192 ticks in stone-furnace)
        if stage == 7:
            phase["stage"] = 8
            return {"cmd": "wait_ticks", "ticks": 240}

        # Stage 8: collect smelted iron-plate from furnace output
        if stage == 8:
            phase["stage"] = 9
            return {
                "cmd": "take_item",
                "unit_number": un,
                "item": "iron-plate",
                "count": 3,
                "inventory_type": "auto",
            }

        return None

    return RuleBasedPolicy(fn=choose)


def test_e2e_freeplay_seed12345_smelt_iron_plate(tmp_path: Path) -> None:
    cfg = FactorioEnvConfig(
        mode="freeplay",
        seed=12345,
        starting_items="none",
        enable_recycler=False,
        pause_when_idle=True,
        game_speed=4.0,
    )
    with FactorioEnv(cfg) as env:
        state0 = env.reset()
        assert state0["ok"] is True
        assert state0["agent"]["initialized"] is True
        assert state0["agent"]["inventory"] == {}
        assert state0["scenario_info"]["active_mods"].get("clef2_agent") == "0.1.0"
        assert "recycler" not in state0["scenario_info"]["active_mods"]

        # Clustered nearby resources should be compact and include stone, iron-ore, coal
        res_names = {r["name"] for r in state0["nearby_resources"]}
        assert {"iron-ore", "coal", "stone"}.issubset(res_names), f"Found resources: {res_names}"
        assert len(state0["nearby_resources"]) <= 20  # clustered patches, not hundreds of raw tiles

        # On-demand recipe inspection
        furnace_recipes = env.get_recipes(detailed=True, filter_substr="stone-furnace")
        assert any(r["name"] == "stone-furnace" for r in furnace_recipes)

        # Honest error check: crafting stone-furnace with empty inventory must fail cleanly
        _, fail_info = env.step({"cmd": "craft", "recipe": "stone-furnace", "count": 1})
        assert fail_info["action_result"]["ok"] is False
        assert fail_info["action_result"]["reason"] == "insufficient_ingredients"
        assert fail_info["action_result"]["details"]["missing_ingredients"]["stone"] == 5

        # Full smelting pipeline via AgentRunner
        runner = AgentRunner(
            env,
            _build_smelting_policy(),
            max_steps=20,
            stop_condition=lambda s: s["agent"]["inventory"].get("iron-plate", 0) >= 1,
        )
        traj = runner.run(
            reset=False,
            save_trajectory_path=_trajectory_dir(tmp_path) / "e2e_freeplay_seed12345_smelt.json",
        )

        assert traj["termination_reason"] == "stop_condition_met", f"Trajectory: {traj['metrics']}"
        assert traj["metrics"]["action_success_rate"] == 1.0
        assert traj["metrics"]["final_inventory"].get("iron-plate", 0) >= 1
        assert traj["metrics"]["production_stats"]["produced"].get("iron-plate", 0) >= 1

        # Verify placed stone-furnace is visible in nearby_entities with status
        final_state = env.get_state()
        furnaces = [e for e in final_state["nearby_entities"] if e["name"] == "stone-furnace"]
        assert len(furnaces) == 1
        assert furnaces[0].get("status") is not None

    _assert_no_lingering_factorio()


def test_e2e_base_supply_scenario() -> None:
    cfg = FactorioEnvConfig(
        mode="scenario",
        scenario="base/supply",
        starting_items="scenario",
        enable_recycler=False,
        pause_when_idle=True,
        game_speed=4.0,
    )
    with FactorioEnv(cfg) as env:
        state0 = env.reset()
        assert state0["ok"] is True
        assert state0["scenario_info"]["level_name"] == "supply"
        assert state0["agent"]["initialized"] is True
        # base/supply gives 8 iron-plate to starting player
        assert state0["agent"]["inventory"].get("iron-plate", 0) == 8
        # Delivery red-chests detected
        chests = state0["scenario_info"].get("delivery_chests", [])
        assert len(chests) == 8
        scenario = state0["scenario_info"]
        assert scenario["source_scenario"] == "base/supply"
        assert scenario["level"] == 1 and scenario["required"] == {"stone": 15}
        assert scenario["delivered"] == {"stone": 0}
        assert scenario["remaining_ticks"] == scenario["started_tick"] + 20160 - state0["tick"]
        far = chests[0]["unit_number"]
        for cmd in ("insert_item", "take_item", "set_recipe"):
            fail = env.send_command({"cmd": cmd, "unit_number": far, "item": "iron-plate",
                                     "count": 1, "recipe": "iron-gear-wheel"})
            assert fail["reason"] == "out_of_reach"
        near = chests[-1]["unit_number"]
        assert env.send_command({"cmd": "mine_entity", "unit_number": near})["reason"] == "not_hand_minable"
        req = {"unit_number": near, "item": "iron-plate", "count": 3}
        assert env.send_command({**req, "cmd": "insert_item"})["details"]["inserted"] == 3
        chest = env.get_state()["scenario_info"]["delivery_chests"][-1]
        assert chest["contents"] == {"iron-plate": 3}
        assert env.send_command({**req, "cmd": "take_item", "count": 5})["details"]["taken"] == 3
        assert env.get_state()["agent"]["inventory"] == {"iron-plate": 8}

        # Perform real actions: wait + mine 2 stone
        s1, info1 = env.step({"cmd": "wait_ticks", "ticks": 15})
        assert info1["action_result"]["ok"] is True
        assert s1["tick"] == state0["tick"] + 15
        assert s1["scenario_info"]["remaining_ticks"] == scenario["remaining_ticks"] - 15

        s2, info2 = env.step(
            {"cmd": "mine_nearest", "resource_name": "stone", "count": 2, "max_ticks": 1800}
        )
        assert info2["action_result"]["ok"] is True
        assert s2["agent"]["inventory"].get("stone", 0) >= 2
        nearest = min(chests, key=lambda c: sum(
            (s2["agent"]["position"][axis] - c["position"][axis]) ** 2 for axis in ("x", "y")))
        _, walk = env.step({"cmd": "walk_to", **nearest["position"], "radius": 5})
        assert walk["action_result"]["ok"]
        deposit = env.send_command({"cmd": "insert_item", "unit_number": nearest["unit_number"],
                                    "item": "stone", "count": 2})
        assert deposit["details"]["inserted"] == 2
        s3, _ = env.step({"cmd": "wait_ticks", "ticks": 60})
        assert s3["scenario_info"]["delivered"] == {"stone": 2}
        assert all(not c["contents"] for c in s3["scenario_info"]["delivery_chests"])

    _assert_no_lingering_factorio()


def test_e2e_determinism_fixed_seed() -> None:
    """Two independent runs with identical seed & action sequence must yield identical outcomes."""
    fixed_actions = [
        {"cmd": "walk_to", "x": 6.0, "y": -4.0, "radius": 1.0, "max_ticks": 600},
        {"cmd": "mine_nearest", "resource_name": "stone", "count": 5, "max_ticks": 1800},
        {"cmd": "craft", "recipe": "stone-furnace", "count": 1, "max_ticks": 600},
        {"cmd": "wait_ticks", "ticks": 30},
    ]

    results: list[dict[str, Any]] = []
    for _ in range(2):
        cfg = FactorioEnvConfig(
            mode="freeplay",
            seed=12345,
            starting_items="none",
            enable_recycler=False,
            pause_when_idle=True,
            game_speed=4.0,
        )
        with FactorioEnv(cfg) as env:
            runner = AgentRunner(env, RuleBasedPolicy(actions=fixed_actions), max_steps=10)
            traj = runner.run(reset=True)
            results.append(traj)

    r1, r2 = results
    assert r1["metrics"]["action_success_rate"] == 1.0
    assert r2["metrics"]["action_success_rate"] == 1.0
    assert r1["metrics"]["final_inventory"] == r2["metrics"]["final_inventory"]
    assert r1["metrics"]["final_inventory"].get("stone-furnace") == 1
    assert r1["metrics"]["production_stats"] == r2["metrics"]["production_stats"]
    assert r1["final_state"]["agent"]["position"] == r2["final_state"]["agent"]["position"]
    assert [s["tick_delta"] for s in r1["steps"]] == [s["tick_delta"] for s in r2["steps"]]
    assert [s["agent_position"] for s in r1["steps"]] == [s["agent_position"] for s in r2["steps"]]

    _assert_no_lingering_factorio()


def _fixture_lua(env, script):
    # Only in disposable tests. A harmless first invocation absorbs the achievement warning.
    client = env._require_rcon()
    client.command('/sc rcon.print("fixture")')
    reply = client.command('/sc local c=game.surfaces[1].find_entities_filtered{type="character"}[1]; '
                           + script + '; rcon.print("fixture-ok")')
    assert reply.strip() == "fixture-ok", reply


def test_e2e_cancellation_dead_character_and_invalid_requests():
    with FactorioEnv(FactorioEnvConfig(starting_items="scenario", game_speed=1)) as env:
        initial = env.reset()
        inv = initial["agent"]["inventory"]
        for ticks in (0, 1, 2, 15):
            before = env.get_state()["tick"]
            state, info = env.step({"cmd": "wait_ticks", "ticks": ticks})
            assert state["tick"] == before + ticks
            assert info["action_result"]["details"]["waited"] == ticks
            assert state["agent"]["tick_paused"]
        for req in (
            {"cmd": "walk_to", "x": 1e20, "y": 0},
            {"cmd": "walk_to", "x": {}, "y": 0},
            {"cmd": "walk_to", "x": 0, "y": 3, "max_ticks": -1},
            {"cmd": "mine_nearest", "resource_name": "nonexistent"},
            {"cmd": "mine_nearest", "resource_name": "character"},
            {"cmd": "mine_nearest", "resource_name": "stone", "search_radius": 0},
            {"cmd": "mine_entity", "unit_number": initial["agent"]["unit_number"]},
            {"cmd": "mine_entity", "unit_number": 4294967295},
            {"cmd": "mine_entity", "unit_number": 1.2},
            {"cmd": "craft", "recipe": "bad"},
            {"cmd": "place_entity", "item": "stone-furnace", "x": 28, "y": 0},
            {"cmd": "place_entity", "item": "stone-furnace", "x": 9.7, "y": 1.6},
            {"cmd": "place_entity", "item": "nonexistent", "x": 2, "y": 3},
            {"cmd": "place_entity", "item": "stone-furnace", "direction": 1.5, "x": 3, "y": 0},
            {"cmd": "take_item", "unit_number": 1, "count": 1, "item": "never"},
            {"cmd": "insert_item", "unit_number": 1, "count": 0, "item": "wood"},
            {"cmd": "start_research", "tech_name": "unknown"},
            {"cmd": "start_research", "tech_name": "automation"},
            {"cmd": "set_config", "default_resource_radius": -1},
            {"cmd": "init_agent", "x": 10, "y": 1},
            {"cmd": "not_a_command"},
        ):
            response = env.send_command(req)
            assert not response["ok"] and response.get("error") != "internal_lua_error", (req, response)
        assert env.send_command({"cmd": "start_research", "tech_name": "steam-power"})["reason"] == "trigger_research"
        assert env.get_state()["agent"]["inventory"] == inv
        assert not env.get_state()["nearby_entities"]
        craft = {"cmd": "craft", "recipe": "iron-gear-wheel", "count": 4}
        state, info = env.step({**craft, "max_ticks": 1})
        assert info["action_result"]["reason"] == "craft_timeout"
        assert state["agent"]["inventory"] == inv and not state["agent"]["crafting_queue"]
        started = env.send_command(craft)
        assert started["busy"]
        result = env.send_command({"cmd": "stop_action", "action_id": started["action_id"] + 1})
        assert not result["ok"] and result["busy"]
        assert env.send_command({"cmd": "stop_action"})["cancelled_action"] == "craft"
        state = env.get_state()
        assert not state["agent"]["busy"] and state["agent"]["tick_paused"]
        assert not state["agent"]["crafting_queue"] and state["agent"]["inventory"] == inv
        assert not state["last_action_result"]["ok"]
        assert env.send_command({"cmd": "stop_action"})["ok"]
        assert env.get_state()["last_action_result"] == state["last_action_result"]
        long_wait = {"cmd": "wait_ticks", "ticks": 10000}
        _, info = env.step(long_wait, wait_complete=False)
        assert info["action_result"]["status"] == "pending"
        state, rejected = env.step(craft, timeout=0)
        assert rejected["action_result"]["reason"] == "agent_busy" and state["agent"]["busy"]
        assert not rejected["wall_timeout"]
        env.send_command({"cmd": "stop_action"})
        state, info = env.step(long_wait, timeout=0.01)
        assert info["wall_timeout"] and not info["action_result"]["ok"]
        assert state["agent"]["tick_paused"] and not state["agent"]["busy"]
        assert env.send_command({"cmd": "set_config", "pause_when_idle": False})["tick_paused"] is False
        assert env.send_command({"cmd": "set_config", "pause_when_idle": True})["tick_paused"] is True
        assert env.send_command({"cmd": "walk_to", "x": 400, "y": 0})["busy"]
        _fixture_lua(env, "c.die()")
        # The next tick must end the broken action and pause again.
        import time
        for _ in range(50):
            if not env.send_command({"cmd": "ping"})["busy"]:
                break
            time.sleep(0.01)
        dead = env.get_state()
        assert not dead["agent"]["initialized"] and dead["agent"]["tick_paused"]
        assert dead["last_action_result"]["reason"] == "agent_character_invalid"
        _, info = env.step({"cmd": "walk_to", "x": 1, "y": 0})
        assert info["action_result"]["reason"] == "agent_character_unavailable"
        assert not env.get_state()["agent"]["initialized"]
        assert env.send_command({"cmd": "init_agent", "starting_items": "scenario"})["inventory"] == {}
    _assert_no_lingering_factorio()


def test_e2e_entity_transfers_recipe_and_obstruction():
    with FactorioEnv(FactorioEnvConfig(starting_items="scenario", game_speed=8)) as env:
        initial = env.reset()
        state, info = env.step({"cmd": "place_entity", "item": "stone-furnace", "x": 3, "y": 0})
        un = info["action_result"]["details"]["unit_number"]
        assert state["agent"]["inventory"].get("stone-furnace", 0) == 0
        for label in ("bogus", "output", "chest"):
            response = env.send_command({"cmd": "insert_item", "unit_number": un, "item": "wood",
                                         "count": 1, "inventory_type": label})
            assert not response["ok"] and response["reason"] == "inventory_not_available"
        assert env.send_command({"cmd": "set_recipe", "unit_number": un,
                                 "recipe": "iron-plate"})["reason"] == "set_recipe_unsupported"
        state, info = env.step({"cmd": "walk_to", "x": 3, "y": 0, "radius": 0.1, "max_ticks": 210})
        assert info["action_result"]["reason"] in ("walk_timeout", "stuck")
        assert state["agent"]["tick_paused"]
        state, info = env.step({"cmd": "mine_entity", "unit_number": un, "max_ticks": 200})
        assert info["action_result"]["ok"]
        assert state["agent"]["inventory"] == initial["agent"]["inventory"]
        _fixture_lua(env, 'c.insert{name="assembling-machine-1",count=1}; '
                     'for _,t in pairs(c.force.technologies["automation"].prerequisites) do t.researched=true end')
        research = env.send_command({"cmd": "start_research", "tech_name": "automation"})
        assert research["ok"] and research["details"]["current_research"] == "automation"
        assert not env.send_command({"cmd": "start_research", "tech_name": "automation"})["ok"]
        placement = env.send_command({"cmd": "place_entity", "item": "assembling-machine-1", "x": 5, "y": 0})
        un = placement["details"]["unit_number"]
        recipe = {"cmd": "set_recipe", "unit_number": un}
        assert env.send_command({**recipe, "recipe": "iron-gear-wheel"})["ok"]
        transfer = env.send_command({"cmd": "insert_item", "unit_number": un, "item": "iron-plate", "count": 3})
        assert transfer["details"]["inserted"] == 3
        assert env.get_state()["agent"]["inventory"]["iron-plate"] == 5
        assert env.send_command({**recipe, "recipe": "bad"})["reason"] == "unknown_recipe"
        assert env.send_command({**recipe, "recipe": "iron-plate"})["reason"] == "incompatible_recipe"
        assert env.get_state()["nearby_entities"][0]["recipe"] == "iron-gear-wheel"
        assert env.send_command({**recipe, "recipe": ""})["ok"]
        assert env.get_state()["agent"]["inventory"]["iron-plate"] == 8
    _assert_no_lingering_factorio()


def test_e2e_wave_defense_preview():
    cfg = FactorioEnvConfig(mode="scenario", scenario="base/wave-defense", starting_items="scenario")
    with FactorioEnv(cfg) as env:
        s = env.reset()
        info = s["scenario_info"]
        assert info["level_name"] == "wave-defense" and info["phase"] == "preview"
        assert info["source_scenario"] == cfg.scenario
        assert "silo" in info["objective"] and "remaining_ticks" not in info
        assert not info.get("delivery_chests")
        assert s["agent"]["initialized"] and s["agent"]["inventory"] == {}
        assert s["surface"] == "nauvis"
        assert env.send_command({"cmd": "start_research", "tech_name": "automation"})["reason"] == "research_disabled"
        assert env.step({"cmd": "wait_ticks", "ticks": 1})[0]["tick"] == s["tick"] + 1
    _assert_no_lingering_factorio()


def test_e2e_tick_error_recovery_and_reset_cleanup(tmp_path, monkeypatch):
    import shutil
    from factorio_clef2.env import DEFAULT_MOD_SRC

    # Fault injection applies only to a temporary mod copy.
    mod = tmp_path / DEFAULT_MOD_SRC.name
    shutil.copytree(DEFAULT_MOD_SRC, mod)
    actions = mod / "actions.lua"
    src = actions.read_text()
    needle = "function actions.on_tick()"
    assert src.count(needle) == 1
    actions.write_text(src.replace(needle, needle + '''
  if storage.action and not storage.injected then
    storage.injected = true
    error("test tick fault")
  end'''))
    env = FactorioEnv(FactorioEnvConfig(mode="scenario", mod_src=mod, work_root=tmp_path))
    with env:
        env.reset()
        state, info = env.step({"cmd": "wait_ticks", "ticks": 5})
        assert info["action_result"]["reason"] == "tick_error"
        assert not state["agent"]["busy"] and state["agent"]["tick_paused"]
        assert env.step({"cmd": "wait_ticks", "ticks": 1})[1]["action_result"]["ok"]
    procs = []

    def fail():
        procs.append(env._proc)
        raise RuntimeError("simulated failure after startup")

    monkeypatch.setattr(env, "get_state", fail)
    with pytest.raises(RuntimeError, match="simulated failure"):
        env.reset()
    assert procs[0].poll() is not None
    assert env._proc is env._rcon is env._log_file is env.run_dir is None
    _assert_no_lingering_factorio()
