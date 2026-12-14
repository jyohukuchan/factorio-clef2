"""Unit tests for CandidateActionGenerator, official `/v1/systemone` Clef2SystemOnePolicy, and ab_bench."""

from __future__ import annotations

import json
from typing import Any

import pytest

from factorio_clef2 import (
    CandidateActionGenerator,
    Clef2OpenAIPolicy,
    Clef2PolicyConfig,
    Clef2SystemOnePolicy,
    CompactJsonFormatter,
    DefaultActionInterface,
    DiffAndGridFormatter,
    InvalidPolicyOutput,
    MockSystemOneServer,
    OpenAIChatPolicy,
    PersistentEntityRegistryMemory,
    SummaryScratchpadMemory,
    build_systemone_request,
    build_task_spec,
    extract_task_milestones,
    format_markdown_table,
    make_systemone_response,
    max_craftable_count,
    parse_candidate_selection_response,
    parse_systemone_response,
    summarize_trajectory,
    validate_systemone_request,
)
from factorio_clef2.ab_bench import build_memory, parse_args


def _sample_state(
    *,
    tick: int = 100,
    inv: dict[str, int] | None = None,
    entities: list[dict[str, Any]] | None = None,
    resources: list[dict[str, Any]] | None = None,
    scenario: dict[str, Any] | None = None,
    available_recipes: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "ok": True,
        "tick": tick,
        "surface": "nauvis",
        "scenario_info": scenario or {"level_name": "freeplay", "game_finished": False},
        "agent": {
            "initialized": True,
            "position": {"x": 0.0, "y": 0.0},
            "health": 250,
            "reach_distance": 10.0,
            "build_distance": 10.0,
            "inventory": inv if inv is not None else {},
            "crafting_queue_size": 0,
        },
        "nearby_resources": resources
        if resources is not None
        else [
            {"name": "stone", "nearest": {"x": 4.0, "y": 0.0}, "distance": 4.0, "total_amount": 5000},
            {"name": "iron-ore", "nearest": {"x": 8.0, "y": 2.0}, "distance": 8.25, "total_amount": 12000},
            {"name": "coal", "nearest": {"x": -6.0, "y": 5.0}, "distance": 7.81, "total_amount": 9000},
            {"name": "crude-oil", "nearest": {"x": 12.0, "y": 0.0}, "distance": 12.0, "total_amount": 100000},
            {"name": "uranium-ore", "nearest": {"x": 15.0, "y": 0.0}, "distance": 15.0, "total_amount": 20000},
        ],
        "nearby_entities": entities if entities is not None else [],
        "production_stats": {"produced": {}, "consumed": {}},
        "research": {"current": None, "progress": 0},
        "available_recipes": available_recipes
        if available_recipes is not None
        else [
            "stone-furnace",
            "iron-gear-wheel",
            "copper-cable",
            "electronic-circuit",
            "burner-mining-drill",
            "transport-belt",
            "wooden-chest",
            "iron-chest",
        ],
        "last_action_result": None,
    }


def test_candidate_generator_legality_and_determinism() -> None:
    gen = CandidateActionGenerator(max_candidates=12)
    iface = DefaultActionInterface()

    # 1. Empty state still produces a legal wait_ticks candidate
    empty_cands = gen.generate({})
    assert len(empty_cands) == 1
    assert empty_cands.candidates[0].key == "act_00"
    assert empty_cands.candidates[0].action["cmd"] == "wait_ticks"
    iface.validate_action(empty_cands.candidates[0].action)

    # 2. Resource legality: skips non-hand-mineable crude-oil & uranium-ore; deterministic order
    s0 = _sample_state(inv={"stone": 4})
    c0_a = gen.generate(s0, goal="Smelt iron-plate")
    c0_b = gen.generate(s0, goal="Smelt iron-plate")
    assert c0_a == c0_b
    cmds_and_res = [(c.action["cmd"], c.action.get("resource_name")) for c in c0_a.candidates]
    assert ("mine_nearest", "stone") in cmds_and_res
    assert ("mine_nearest", "coal") in cmds_and_res
    assert ("mine_nearest", "iron-ore") in cmds_and_res
    assert ("mine_nearest", "crude-oil") not in cmds_and_res
    assert ("mine_nearest", "uranium-ore") not in cmds_and_res
    # 4 stone is NOT enough to craft stone-furnace (needs 5)
    assert not any(c.action.get("recipe") == "stone-furnace" for c in c0_a.candidates)

    # 3. With 5 stone, stone-furnace craft becomes legal
    s1 = _sample_state(inv={"stone": 5})
    c1 = gen.generate(s1)
    assert any(c.action["cmd"] == "craft" and c.action["recipe"] == "stone-furnace" for c in c1.candidates)

    # 4. Recursive hand-crafting check (burner-mining-drill = 3 gear [6 iron] + 1 furnace [5 stone] + 3 iron = 9 iron + 5 stone)
    enabled = frozenset({"stone-furnace", "iron-gear-wheel", "burner-mining-drill"})
    assert max_craftable_count("burner-mining-drill", {"iron-plate": 8, "stone": 5}, enabled) == 0
    assert max_craftable_count("burner-mining-drill", {"iron-plate": 9, "stone": 5}, enabled) == 1

    # 5. Reachability & furnace input compatibility check
    s2 = _sample_state(
        inv={"coal": 4, "iron-ore": 5, "copper-ore": 3, "stone-furnace": 1},
        entities=[
            {
                "unit_number": 10,
                "name": "stone-furnace",
                "type": "furnace",
                "position": {"x": 3.0, "y": 0.0},
                "distance": 3.0,
                "status": "no_fuel",
                "inventories": {"input": {"copper-ore": 2}, "output": {"copper-plate": 1}},
            },
            {
                "unit_number": 20,
                "name": "stone-furnace",
                "type": "furnace",
                "position": {"x": 20.0, "y": 0.0},
                "distance": 20.0,
                "status": "no_fuel",
            },
        ],
    )
    c2 = gen.generate(s2)
    assert len(c2) <= 12
    # Reachable furnace #10: take copper-plate, insert coal fuel, insert copper-ore (NOT iron-ore!), place furnace, walk to #20
    actions = [c.action for c in c2.candidates]
    for act in actions:
        iface.validate_action(act)
    assert any(a["cmd"] == "take_item" and a["unit_number"] == 10 and a["item"] == "copper-plate" for a in actions)
    assert any(a["cmd"] == "insert_item" and a["unit_number"] == 10 and a["item"] == "coal" for a in actions)
    assert any(a["cmd"] == "insert_item" and a["unit_number"] == 10 and a["item"] == "copper-ore" for a in actions)
    assert not any(a["cmd"] == "insert_item" and a["unit_number"] == 10 and a["item"] == "iron-ore" for a in actions)
    assert not any(a["cmd"] == "insert_item" and a["unit_number"] == 20 for a in actions)
    assert any(a["cmd"] == "walk_to" and a["x"] == 20.0 for a in actions)
    assert any(a["cmd"] == "place_entity" and a["item"] == "stone-furnace" for a in actions)

    # 6. Supply scenario delivery chest reach & wait
    s_sup_far = _sample_state(
        inv={"stone": 5},
        scenario={
            "level_name": "supply",
            "level": 1,
            "required": {"stone": 15},
            "delivered": {"stone": 0},
            "delivery_chests": [{"unit_number": 99, "position": {"x": 18.0, "y": 0.0}, "contents": {}}],
        },
    )
    c_sup_far = gen.generate(s_sup_far)
    assert any(c.action["cmd"] == "walk_to" and c.action["x"] == 18.0 for c in c_sup_far.candidates)
    assert not any(c.action["cmd"] == "insert_item" and c.action["unit_number"] == 99 for c in c_sup_far.candidates)

    s_sup_near = _sample_state(
        inv={"stone": 5},
        scenario={
            "level_name": "supply",
            "level": 1,
            "required": {"stone": 15},
            "delivered": {"stone": 0},
            "delivery_chests": [{"unit_number": 99, "position": {"x": 4.0, "y": 0.0}, "contents": {}}],
        },
    )
    c_sup_near = gen.generate(s_sup_near)
    assert any(
        c.action["cmd"] == "insert_item" and c.action["unit_number"] == 99 and c.action["item"] == "stone"
        for c in c_sup_near.candidates
    )


def test_official_systemone_request_schema_and_prefix_cache_invariance() -> None:
    policy = Clef2SystemOnePolicy(
        Clef2PolicyConfig(
            model="Cloudflare/clef-2",
            goal="Bootstrap smelting and produce iron-plate.",
            systemone_mode="system1",
            max_candidates=10,
        ),
        formatter=CompactJsonFormatter(),
    )
    mem = SummaryScratchpadMemory(window_size=4)
    s0 = _sample_state(tick=10, inv={})
    mem.reset(s0, goal=policy.config.goal)

    req0, cands0 = policy.build_systemone_payload(s0, 0, mem, CompactJsonFormatter())
    validate_systemone_request(req0)
    assert set(req0.keys()) == {"model", "state", "questions"}
    assert set(req0["state"].keys()) == {"a_static", "b_dynamic"}
    assert set(req0["questions"].keys()) == {"next_action", "phase", "stuck_or_looping", "plan_progress"}
    assert req0["questions"]["next_action"]["type"] == "choice"
    assert req0["questions"]["next_action"]["criteria"] == cands0.criteria
    assert req0["questions"]["phase"]["type"] == "choice"
    assert req0["questions"]["stuck_or_looping"]["type"] == "noul"
    assert req0["questions"]["plan_progress"]["type"] == "score"
    assert isinstance(req0["questions"]["plan_progress"]["criteria"], list)

    # Simulate next step with mutated dynamic state & memory
    s1 = _sample_state(tick=240, inv={"stone": 5, "coal": 3})
    mem.record_step(
        {"step": 0, "tick_before": 10, "tick_after": 240, "tick_delta": 230,
         "action": {"cmd": "mine_nearest", "resource_name": "stone", "count": 5},
         "action_result": {"ok": True}},
        s1,
    )
    req1, _ = policy.build_systemone_payload(s1, 1, mem, CompactJsonFormatter())
    req1_grid, _ = policy.build_systemone_payload(s1, 1, mem, DiffAndGridFormatter())

    # Under official render() (`sort_keys=True, separators=(",",":")`), `a_static` MUST be first and byte-identical!
    ser0 = json.dumps(req0["state"], ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    ser1 = json.dumps(req1["state"], ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    ser1_grid = json.dumps(req1_grid["state"], ensure_ascii=False, separators=(",", ":"), sort_keys=True)

    assert ser0.startswith('{"a_static":')
    prefix0 = ser0.split(',"b_dynamic":', 1)[0]
    prefix1 = ser1.split(',"b_dynamic":', 1)[0]
    prefix1_grid = ser1_grid.split(',"b_dynamic":', 1)[0]
    assert prefix0 == prefix1 == prefix1_grid
    assert "local_grid" in req1_grid["state"]["b_dynamic"]
    assert "local_grid" not in req1["state"]["b_dynamic"]


def test_clef2_systemone_pure_mode_zero_output_tokens() -> None:
    with MockSystemOneServer() as srv:
        policy = Clef2SystemOnePolicy(
            Clef2PolicyConfig(
                base_url=srv.base_url,
                model="Cloudflare/clef-2",
                systemone_mode="system1",
                goal="Bootstrap smelting and produce iron-plate.",
            )
        )
        state = _sample_state(tick=4, inv={})
        action = policy.select_action(state, 0, [])
        assert action is not None
        assert action["cmd"] == "mine_nearest"
        assert action["resource_name"] == "stone"
        assert policy.systemone_calls == 1
        assert policy.chat_calls == 0
        assert policy.system1_accepts == 1
        assert policy.system2_fallbacks == 0
        assert policy.systemone_input_tokens > 0
        assert policy.systemone_output_tokens == 0
        assert policy.chat_output_tokens == 0
        assert policy.last_systemone_judgment is not None
        assert policy.last_systemone_judgment["decision_source"] == "system1"
        assert policy.last_systemone_judgment["phase"]["choice"] == "gather_raw"
        assert len(srv.systemone_requests) == 1
        assert len(srv.chat_requests) == 0


def test_clef2_systemone_hybrid_confidence_gate_and_stuck_fallback() -> None:
    scenario_cfg = {"mode": "confident"}

    def s1_handler(req: dict[str, Any]) -> dict[str, Any]:
        criteria = req["questions"]["next_action"]["criteria"]
        keys = list(criteria.keys())
        m = scenario_cfg["mode"]
        if m == "confident":
            probs = {k: (0.92 if k == keys[0] else 0.08 / max(1, len(keys) - 1)) for k in keys}
            return make_systemone_response(req, next_action_probs=probs, phase_choice="gather_raw", stuck_prob=0.05)
        if m == "low_conf":
            probs = {k: (0.38 if k == keys[0] else 0.62 / max(1, len(keys) - 1)) for k in keys}
            return make_systemone_response(req, next_action_probs=probs, phase_choice="gather_raw", stuck_prob=0.10)
        if m == "stuck":
            probs = {k: (0.95 if k == keys[0] else 0.05 / max(1, len(keys) - 1)) for k in keys}
            return make_systemone_response(req, next_action_probs=probs, phase_choice="bootstrap_smelt", stuck_prob=0.85)
        probs = {k: (0.30 if k == keys[0] else 0.70 / max(1, len(keys) - 1)) for k in keys}
        return make_systemone_response(req, next_action_probs=probs, phase_choice="automate", stuck_prob=0.91)

    with MockSystemOneServer(systemone_handler=s1_handler) as srv:
        policy = Clef2SystemOnePolicy(
            Clef2PolicyConfig(
                base_url=srv.base_url,
                model="Qwen/Qwen4-35B-A3B",
                systemone_model="Cloudflare/clef-2",
                systemone_mode="hybrid",
                confidence_threshold=0.60,
                stuck_threshold=0.70,
            )
        )
        st = _sample_state(tick=10)

        # 1. High confidence + not stuck -> System 1 fast accept
        scenario_cfg["mode"] = "confident"
        act1 = policy.select_action(st, 0, [])
        assert act1 is not None
        assert policy.system1_accepts == 1
        assert policy.system2_fallbacks == 0
        assert policy.chat_calls == 0

        # 2. Low confidence + not stuck -> System 2 fallback with SYSTEMONE_JUDGMENT
        scenario_cfg["mode"] = "low_conf"
        act2 = policy.select_action(st, 1, [])
        assert act2 is not None
        assert policy.system2_fallbacks == 1
        assert policy.chat_calls == 1
        assert policy.stuck_detections == 0
        chat_user_msg = srv.chat_requests[-1]["messages"][-1]["content"]
        assert "SYSTEMONE_JUDGMENT:" in chat_user_msg
        injected = json.loads(chat_user_msg.split("SYSTEMONE_JUDGMENT:", 1)[1])
        assert injected["fallback_reason"] == "low_confidence"
        assert len(injected["next_action"]["top_candidates"]) >= 1

        # 3. High confidence BUT stuck_or_looping -> System 2 fallback + stuck_detections += 1
        scenario_cfg["mode"] = "stuck"
        act3 = policy.select_action(st, 2, [])
        assert act3 is not None
        assert policy.system2_fallbacks == 2
        assert policy.chat_calls == 2
        assert policy.stuck_detections == 1
        injected3 = json.loads(
            srv.chat_requests[-1]["messages"][-1]["content"].split("SYSTEMONE_JUDGMENT:", 1)[1]
        )
        assert injected3["fallback_reason"] == "stuck_or_looping"
        assert injected3["stuck_or_looping"]["is_stuck"] is True

        # 4. Both low confidence and stuck
        scenario_cfg["mode"] = "both"
        act4 = policy.select_action(st, 3, [])
        assert act4 is not None
        assert policy.system2_fallbacks == 3
        assert policy.stuck_detections == 2
        injected4 = json.loads(
            srv.chat_requests[-1]["messages"][-1]["content"].split("SYSTEMONE_JUDGMENT:", 1)[1]
        )
        assert injected4["fallback_reason"] == "low_confidence_and_stuck"


def test_clef2_systemone_split_servers_routing() -> None:
    def low_conf_s1(req: dict[str, Any]) -> dict[str, Any]:
        criteria = req["questions"]["next_action"]["criteria"]
        keys = list(criteria.keys())
        probs = {k: 1.0 / len(keys) for k in keys}
        return make_systemone_response(req, next_action_probs=probs, stuck_prob=0.1)

    with MockSystemOneServer(systemone_handler=low_conf_s1) as s1_srv, MockSystemOneServer() as s2_srv:
        policy = Clef2SystemOnePolicy(
            Clef2PolicyConfig(
                base_url=s2_srv.base_url,
                model="Qwen/Qwen4-35B-A3B",
                systemone_base_url=s1_srv.base_url,
                systemone_model="Cloudflare/clef-2",
                systemone_mode="hybrid",
                confidence_threshold=0.80,
            )
        )
        act = policy.select_action(_sample_state(), 0, [])
        assert act is not None
        assert len(s1_srv.systemone_requests) == 1
        assert len(s1_srv.chat_requests) == 0
        assert s1_srv.systemone_requests[0]["model"] == "Cloudflare/clef-2"
        assert len(s2_srv.systemone_requests) == 0
        assert len(s2_srv.chat_requests) == 1
        assert s2_srv.chat_requests[0]["model"] == "Qwen/Qwen4-35B-A3B"


def test_clef2_systemone_strict_parse_errors_and_retries() -> None:
    def bad_s1(_req: dict[str, Any]) -> dict[str, Any]:
        return {"model": "clef-2", "answers": {"next_action": {"type": "choice", "choice": "act_99", "confidence": 0.9}}}

    with MockSystemOneServer(systemone_handler=bad_s1) as srv:
        # Pure System 1 mode retries and raises InvalidPolicyOutput
        p_pure = Clef2SystemOnePolicy(
            Clef2PolicyConfig(
                base_url=srv.base_url,
                model="Cloudflare/clef-2",
                systemone_mode="system1",
                parse_retries=1,
            )
        )
        with pytest.raises(InvalidPolicyOutput):
            p_pure.select_action(_sample_state(), 0, [])
        assert p_pure.systemone_calls == 2
        assert p_pure.invalid_outputs == 2
        assert p_pure.chat_calls == 0

        # Hybrid mode counts invalid output and gracefully falls back to System 2 chat
        p_hyb = Clef2SystemOnePolicy(
            Clef2PolicyConfig(
                base_url=srv.base_url,
                model="Cloudflare/clef-2",
                systemone_mode="hybrid",
            )
        )
        act = p_hyb.select_action(_sample_state(), 0, [])
        assert act is not None
        assert p_hyb.invalid_outputs == 1
        assert p_hyb.system2_fallbacks == 1
        assert p_hyb.chat_calls == 1


def test_parse_systemone_response_edge_cases() -> None:
    cands = CandidateActionGenerator().generate(_sample_state())
    with pytest.raises(ValueError, match="answers"):
        parse_systemone_response({"model": "clef-2"}, cands)
    with pytest.raises(ValueError, match="next_action"):
        parse_systemone_response({"model": "clef-2", "answers": {}}, cands)
    with pytest.raises(ValueError, match="Invalid probability"):
        parse_systemone_response(
            {
                "model": "clef-2",
                "answers": {
                    "next_action": {
                        "type": "choice",
                        "choice": "act_00",
                        "confidence": 0.5,
                        "probabilities": {"act_00": float("nan")},
                    }
                },
            },
            cands,
        )
    with pytest.raises(ValueError, match="noul"):
        parse_systemone_response(
            {
                "model": "clef-2",
                "answers": {
                    "next_action": {"type": "choice", "choice": "act_00", "confidence": 0.8},
                    "stuck_or_looping": {"type": "noul", "noul": 1.5},
                },
            },
            cands,
        )


def test_ab_bench_summary_markdown_and_cli_args() -> None:
    traj = {
        "harness_config": {
            "formatter": "compact_json",
            "policy": "clef2_systemone:system1:Cloudflare/clef-2",
            "memory": "summary_scratchpad_4",
            "environment": {"seed": 12345},
        },
        "termination_reason": "stop_condition_met",
        "metrics": {
            "steps_executed": 9,
            "actions_succeeded": 9,
            "action_success_rate": 1.0,
            "error_rate": 0.0,
            "elapsed_game_ticks": 2500,
            "episode_seconds": 1.8,
            "mean_decision_ms": 2.4,
            "systemone_calls": 9,
            "chat_calls": 0,
            "system1_accepts": 9,
            "system2_fallbacks": 0,
            "systemone_latency_seconds": 0.018,
            "chat_latency_seconds": 0.0,
            "systemone_input_tokens": 4500,
            "systemone_output_tokens": 0,
            "chat_input_tokens": 0,
            "chat_output_tokens": 0,
            "total_input_tokens": 4500,
            "total_output_tokens": 0,
            "invalid_outputs": 0,
            "stuck_detections": 0,
            "final_inventory": {"iron-plate": 2},
            "production_stats": {
                "produced": {"stone": 5, "iron-ore": 5, "coal": 5, "stone-furnace": 1, "iron-plate": 2}
            },
        },
        "final_state": {"nearby_entities": [{"name": "stone-furnace"}]},
        "steps": [
            {"action": {"cmd": "place_entity", "item": "stone-furnace"}, "action_result": {"ok": True}}
        ],
    }
    milestones = extract_task_milestones("freeplay_smelt", traj)
    assert "placed_stone_furnace" in milestones
    assert "smelted_iron_plate" in milestones

    row = summarize_trajectory("clef2_system1", "freeplay_smelt", traj)
    assert row["goal_reached"] is True
    assert row["output_tokens"] == 0
    assert row["mean_systemone_ms"] == 2.0
    assert row["mean_chat_ms"] is None

    md = format_markdown_table([row])
    assert "| Variant |" in md
    assert "| clef2_system1 |" in md
    assert "4500 / 0" in md

    ns = parse_args(["--task", "base_supply", "--seed", "12345", "--mock-server"])
    assert ns.task == "base_supply"
    assert ns.seed == 12345
    assert ns.mock_server is True


def test_candidates_furnace_walk_purpose_automate_and_supply_l2() -> None:
    gen = CandidateActionGenerator(max_candidates=16)

    # 1. Out-of-reach furnace missing fuel/ore while holding coal + iron-ore
    st_furnace_far = _sample_state(
        inv={"coal": 5, "iron-ore": 5},
        entities=[
            {
                "unit_number": 16,
                "name": "stone-furnace",
                "type": "furnace",
                "position": {"x": 25.0, "y": 0.0},
                "distance": 25.0,
                "status": "no_fuel",
                "inventories": {"fuel": {}, "input": {}, "output": {}},
            }
        ],
    )
    c_far = gen.generate(st_furnace_far)
    walk_cands = [c for c in c_far.candidates if c.action["cmd"] == "walk_to"]
    assert len(walk_cands) == 1
    assert "Walk back to stone-furnace #16" in walk_cands[0].description
    assert "coal" in walk_cands[0].description
    assert "iron-ore" in walk_cands[0].description

    # 2. freeplay_automate: craft burner-mining-drill (not crowded out), place on ore, fuel drill
    st_craft = _sample_state(
        inv={"iron-plate": 12, "stone": 10, "coal": 5, "wood": 4, "copper-plate": 5},
    )
    c_craft = gen.generate(st_craft)
    craft_recipes = [c.action["recipe"] for c in c_craft.candidates if c.action["cmd"] == "craft"]
    assert "burner-mining-drill" in craft_recipes
    assert "stone-furnace" in craft_recipes

    st_place_drill = _sample_state(
        inv={"burner-mining-drill": 1, "coal": 5},
        resources=[
            {"name": "iron-ore", "nearest": {"x": 4.0, "y": 0.0}, "distance": 4.0, "total_amount": 5000},
            {"name": "coal", "nearest": {"x": 22.0, "y": 0.0}, "distance": 22.0, "total_amount": 5000},
        ],
    )
    c_place = gen.generate(st_place_drill)
    assert any(
        c.action["cmd"] == "place_entity" and c.action["item"] == "burner-mining-drill"
        for c in c_place.candidates
    )
    assert any(
        c.action["cmd"] == "walk_to" and "place burner-mining-drill" in c.description
        for c in c_place.candidates
    )

    st_fuel_drill = _sample_state(
        inv={"coal": 5},
        entities=[
            {
                "unit_number": 42,
                "name": "burner-mining-drill",
                "type": "mining-drill",
                "position": {"x": 3.0, "y": 0.0},
                "distance": 3.0,
                "status": "no_fuel",
                "inventories": {"fuel": {}},
            },
            {
                "unit_number": 43,
                "name": "burner-mining-drill",
                "type": "mining-drill",
                "position": {"x": 24.0, "y": 0.0},
                "distance": 24.0,
                "status": "no_fuel",
                "inventories": {"fuel": {}},
            },
        ],
    )
    c_drill = gen.generate(st_fuel_drill)
    assert any(
        c.action["cmd"] == "insert_item" and c.action["unit_number"] == 42 and c.action["item"] == "coal"
        for c in c_drill.candidates
    )
    assert any(
        c.action["cmd"] == "walk_to" and "burner-mining-drill #43" in c.description and "coal" in c.description
        for c in c_drill.candidates
    )

    # 3. base/supply Level 2 progression (iron-plate delivery + walk purpose)
    st_sup_l2_far = _sample_state(
        inv={"iron-plate": 10},
        scenario={
            "level_name": "supply",
            "level": 2,
            "required": {"iron-plate": 30},
            "delivered": {"iron-plate": 5},
            "delivery_chests": [{"unit_number": 99, "position": {"x": 20.0, "y": 0.0}, "contents": {}}],
        },
    )
    c_sup_l2_far = gen.generate(st_sup_l2_far)
    assert any(
        c.action["cmd"] == "walk_to" and "deliver iron-plate" in c.description
        for c in c_sup_l2_far.candidates
    )

    st_sup_l2_near = _sample_state(
        inv={"iron-plate": 10},
        scenario={
            "level_name": "supply",
            "level": 2,
            "required": {"iron-plate": 30},
            "delivered": {"iron-plate": 5},
            "delivery_chests": [{"unit_number": 99, "position": {"x": 4.0, "y": 0.0}, "contents": {}}],
        },
    )
    c_sup_l2_near = gen.generate(st_sup_l2_near)
    assert any(
        c.action["cmd"] == "insert_item"
        and c.action["unit_number"] == 99
        and c.action["item"] == "iron-plate"
        and c.action["count"] == 10
        for c in c_sup_l2_near.candidates
    )


def test_openai_chat_thinking_modes_and_clef2_openai_margin_escalation() -> None:
    from factorio_clef2 import Clef2OpenAIPolicy, OpenAIChatPolicy

    # 1. OpenAIChatPolicy with enable_thinking=False sends chat_template_kwargs
    def chat_handler_think(req: dict[str, Any]) -> dict[str, Any]:
        kwargs = req.get("chat_template_kwargs") or {}
        if kwargs.get("enable_thinking") is False:
            return {
                "choices": [{"message": {"content": '{"cmd":"wait_ticks","ticks":60}'}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 14},
            }
        if kwargs.get("enable_thinking") is True:
            return {
                "choices": [
                    {
                        "message": {
                            "reasoning_content": "Let us wait while smelting.",
                            "content": '<think>check</think>{"cmd":"wait_ticks","ticks":120,"plan_note":"smelt"}',
                        }
                    }
                ],
                "usage": {"prompt_tokens": 130, "completion_tokens": 45},
            }
        return {
            "choices": [{"message": {"reasoning_content": "truncated thought...", "content": ""}}],
            "usage": {"prompt_tokens": 130, "completion_tokens": 256},
        }

    with MockSystemOneServer(chat_handler=chat_handler_think) as srv:
        p_fast = OpenAIChatPolicy(
            Clef2PolicyConfig(
                base_url=srv.base_url,
                model="Qwen/Qwen4-35B-A3B",
                enable_thinking=False,
            )
        )
        act_fast = p_fast.select_action(_sample_state(), 0, [])
        assert act_fast == {"cmd": "wait_ticks", "ticks": 60}
        assert srv.chat_requests[-1]["chat_template_kwargs"] == {"enable_thinking": False}
        assert p_fast.last_decision_meta is not None
        assert p_fast.last_decision_meta["chat_input_tokens"] == 120
        assert p_fast.last_decision_meta["chat_output_tokens"] == 14

        p_think = OpenAIChatPolicy(
            Clef2PolicyConfig(
                base_url=srv.base_url,
                model="Qwen/Qwen4-35B-A3B",
                enable_thinking=True,
                max_tokens=512,
            )
        )
        act_think = p_think.select_action(_sample_state(), 0, [])
        assert act_think == {"cmd": "wait_ticks", "ticks": 120}
        assert p_think.last_reasoning_content == "Let us wait while smelting."
        assert p_think.last_decision_meta["has_reasoning"] is True

        p_trunc = OpenAIChatPolicy(
            Clef2PolicyConfig(
                base_url=srv.base_url,
                model="Qwen/Qwen4-35B-A3B",
                enable_thinking=None,
                parse_retries=0,
            )
        )
        with pytest.raises(InvalidPolicyOutput, match="reasoning_content truncated"):
            p_trunc.select_action(_sample_state(), 0, [])
        assert p_trunc.last_error_reason is not None and "reasoning_content truncated" in p_trunc.last_error_reason

    # 2. Clef2OpenAIPolicy true 2-server hybrid + Top1-Top2 margin gate + separated S1/S2 stats
    def s1_close_margin(req: dict[str, Any]) -> dict[str, Any]:
        keys = list(req["questions"]["next_action"]["criteria"].keys())
        probs = {k: 0.0 for k in keys}
        probs[keys[0]] = 0.55
        if len(keys) > 1:
            probs[keys[1]] = 0.45
        return make_systemone_response(req, next_action_probs=probs, stuck_prob=0.05)

    with MockSystemOneServer(systemone_handler=s1_close_margin) as s1_srv, MockSystemOneServer(
        chat_handler=chat_handler_think
    ) as s2_srv:
        pol = Clef2OpenAIPolicy(
            Clef2PolicyConfig(
                base_url=s2_srv.base_url,
                model="Qwen/Qwen4-35B-A3B",
                systemone_base_url=s1_srv.base_url,
                systemone_model="Cloudflare/clef-2",
                use_systemone=True,
                systemone_mode="hybrid",
                confidence_threshold=0.50,
                confidence_margin_threshold=0.15,
                stuck_threshold=0.70,
                enable_thinking=False,
            )
        )
        act = pol.select_action(_sample_state(), 0, [])
        assert act == {"cmd": "wait_ticks", "ticks": 60}
        assert len(s1_srv.systemone_requests) == 1 and len(s1_srv.chat_requests) == 0
        assert len(s2_srv.chat_requests) == 1 and len(s2_srv.systemone_requests) == 0
        assert pol.systemone_calls == 1 and pol.chat_calls == 1
        assert pol.systemone_input_tokens > 0 and pol.systemone_output_tokens == 0
        assert pol.chat_input_tokens == 120 and pol.chat_output_tokens == 14
        meta = pol.last_decision_meta
        assert meta is not None
        assert meta["decision_source"] == "system2_fallback"
        assert meta["fallback_reason"] == "low_margin"
        gate = meta["escalation_gate"]
        assert gate["confidence"] == 0.55
        assert gate["top1_top2_margin"] == 0.1
        assert gate["confidence_margin_threshold"] == 0.15
        assert gate["escalated"] is True
        assert meta["s1_input_tokens"] > 0 and meta["s1_output_tokens"] == 0
        assert meta["s2_input_tokens"] == 120 and meta["s2_output_tokens"] == 14


def test_persistent_entity_registry_survives_beyond_entity_radius_and_prunes() -> None:
    mem = PersistentEntityRegistryMemory(window_size=4)
    s0 = _sample_state(
        tick=100,
        inv={"stone-furnace": 1, "iron-ore": 5},
        resources=[
            {"name": "iron-ore", "nearest": {"x": 58.5, "y": 5.5}, "center": {"x": 70.0, "y": 6.0}, "distance": 16.5, "total_amount": 200000},
            {"name": "stone", "nearest": {"x": 46.5, "y": 31.5}, "center": {"x": 56.0, "y": 33.0}, "distance": 15.0, "total_amount": 150000},
        ],
    )
    s0["agent"]["position"] = {"x": 56.0, "y": 22.0}
    mem.reset(s0, goal="Smelt iron-plate and build burner-mining-drill")

    # Step 0: place stone-furnace #16 at (58, 22)
    s1 = _sample_state(
        tick=110,
        inv={"iron-ore": 5},
        entities=[
            {
                "unit_number": 16,
                "name": "stone-furnace",
                "type": "furnace",
                "position": {"x": 58.0, "y": 22.0},
                "distance": 2.0,
                "status": "no_fuel",
                "inventories": {"input": {"iron-ore": 5}},
            }
        ],
        resources=s0["nearby_resources"],
    )
    s1["agent"]["position"] = {"x": 56.0, "y": 22.0}
    mem.record_step(
        {
            "step": 0,
            "tick_before": 100,
            "tick_after": 110,
            "tick_delta": 10,
            "action": {"cmd": "place_entity", "item": "stone-furnace", "x": 58.0, "y": 22.0},
            "action_result": {
                "ok": True,
                "details": {"unit_number": 16, "name": "stone-furnace", "position": {"x": 58.0, "y": 22.0}},
            },
        },
        s1,
    )
    assert any("#16" in m and "58.0" in m for m in mem.render_for_prompt()["milestones"])

    # Agent walks 105+ tiles away to coal patch (12.5, -73.0); furnace #16 and iron-ore vanish from live obs!
    s_far = _sample_state(
        tick=900,
        inv={"coal": 5, "burner-mining-drill": 1},
        entities=[],
        resources=[
            {"name": "coal", "nearest": {"x": 10.5, "y": -65.5}, "center": {"x": 11.0, "y": -78.0}, "distance": 7.7, "total_amount": 300000},
        ],
    )
    s_far["agent"]["position"] = {"x": 12.5, "y": -73.0}
    for step_i in range(1, 7):
        mem.record_step(
            {
                "step": step_i,
                "tick_before": 110 + step_i * 100,
                "tick_after": 210 + step_i * 100,
                "tick_delta": 100,
                "action": {"cmd": "mine_nearest", "resource_name": "coal", "count": 5},
                "action_result": {"ok": True},
            },
            s_far,
        )

    # Sliding window of 4 has long evicted step 0, yet PersistentEntityRegistry retains #16 & iron-ore!
    prompt_mem = mem.render_for_prompt()
    assert len(prompt_mem["recent_steps"]) == 4
    known_e = {e["unit_number"]: e for e in prompt_mem["known_entities"]}
    assert 16 in known_e
    assert known_e[16]["position"] == {"x": 58.0, "y": 22.0}
    assert known_e[16]["status"] == "no_fuel"
    known_r = {r["name"]: r for r in prompt_mem["known_resources"]}
    assert "iron-ore" in known_r and "coal" in known_r

    # CandidateActionGenerator receives known_entities/known_resources and still generates walk_to #16 + iron-ore!
    gen = CandidateActionGenerator(max_candidates=16)
    cands = gen.generate(
        s_far,
        known_entities=mem.get_known_entities(),
        known_resources=mem.get_known_resources(),
    )
    walk_cands = [c for c in cands.candidates if c.action["cmd"] == "walk_to"]
    furnace_walks = [c for c in walk_cands if "stone-furnace #16" in c.description]
    assert len(furnace_walks) == 1
    assert "coal" in furnace_walks[0].description
    assert furnace_walks[0].action["x"] == 58.0 and furnace_walks[0].action["y"] == 22.0
    assert furnace_walks[0].action["max_ticks"] >= 1800
    assert any("iron-ore patch to place burner-mining-drill" in c.description for c in walk_cands)
    # Registry-only entity must NEVER produce illegal out-of-reach insert_item
    assert not any(c.action["cmd"] == "insert_item" and c.action.get("unit_number") == 16 for c in cands.candidates)

    # Pruning test 1: explicit mine_entity removal
    mem.record_step(
        {
            "step": 7,
            "tick_before": 900,
            "tick_after": 950,
            "tick_delta": 50,
            "action": {"cmd": "mine_entity", "unit_number": 16},
            "action_result": {"ok": True},
        },
        s_far,
    )
    assert all(e["unit_number"] != 16 for e in mem.get_known_entities())

    # Pruning test 2: disappeared while agent is close (within visibility_prune_radius=48)
    s_near_chest = _sample_state(
        tick=1000,
        entities=[
            {"unit_number": 77, "name": "wooden-chest", "type": "container", "position": {"x": 20.0, "y": -70.0}, "distance": 8.0}
        ],
    )
    s_near_chest["agent"]["position"] = {"x": 12.5, "y": -73.0}
    mem.record_step({"step": 8, "tick_after": 1000, "action": {"cmd": "wait_ticks", "ticks": 60}, "action_result": {"ok": True}}, s_near_chest)
    assert any(e["unit_number"] == 77 for e in mem.get_known_entities())

    s_chest_gone = _sample_state(tick=1060, entities=[])
    s_chest_gone["agent"]["position"] = {"x": 12.5, "y": -73.0}
    mem.record_step({"step": 9, "tick_after": 1060, "action": {"cmd": "wait_ticks", "ticks": 60}, "action_result": {"ok": True}}, s_chest_gone)
    assert all(e["unit_number"] != 77 for e in mem.get_known_entities())


def test_candidate_constrained_s2_selection_plan_note_reflow_and_rejection() -> None:
    gen = CandidateActionGenerator(max_candidates=16)
    st = _sample_state(inv={"iron-plate": 9, "stone": 5})
    cands = gen.generate(st)
    drill_idx = next(
        i for i, c in enumerate(cands.candidates)
        if c.action["cmd"] == "craft" and c.action.get("recipe") == "burner-mining-drill"
    )

    # 1. Parser accepts valid JSON (including <think> block) and rejects invalid/out-of-range
    idx, act, note = parse_candidate_selection_response(
        f'<think>We have 9 plates and 5 stone.</think>{{"candidate_index": {drill_idx}, "plan_note": "Craft burner-mining-drill next"}}',
        cands,
    )
    assert idx == drill_idx
    assert act == {"cmd": "craft", "recipe": "burner-mining-drill", "count": 1, "max_ticks": 1800}
    assert note == "Craft burner-mining-drill next"

    for bad in (
        f'{{"candidate_index": {len(cands)}}}',
        '{"candidate_index": -1}',
        '{"candidate_index": true}',
        '{"candidate_index": "0"}',
        '{"plan_note": "missing index"}',
        '<think>unclosed {"candidate_index": 0}',
    ):
        with pytest.raises(ValueError):
            parse_candidate_selection_response(bad, cands)

    # 2. Standalone OpenAIChatPolicy in candidate_constrained mode retries on out-of-range and records plan_note
    chat_replies = iter([
        {
            "choices": [{"message": {"content": '{"candidate_index": 999, "plan_note": "bad"}'}}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 12},
        },
        {
            "choices": [{"message": {"content": f'{{"candidate_index": {drill_idx}, "plan_note": "Craft drill then place on iron-ore"}}'}}],
            "usage": {"prompt_tokens": 220, "completion_tokens": 18},
        },
    ])
    with MockSystemOneServer(chat_handler=lambda _req: next(chat_replies)) as srv:
        mem = PersistentEntityRegistryMemory(window_size=4)
        mem.reset(st, goal="Build and place burner-mining-drill")
        pol = OpenAIChatPolicy(
            Clef2PolicyConfig(
                base_url=srv.base_url,
                model="Qwen/Qwen4-35B-A3B",
                candidate_constrained=True,
                parse_retries=1,
                enable_thinking=False,
            )
        )
        chosen = pol.select_action(st, 0, [], memory=mem)
        assert chosen == {"cmd": "craft", "recipe": "burner-mining-drill", "count": 1, "max_ticks": 1800}
        assert pol.invalid_outputs == 1
        assert pol.chat_calls == 2
        assert mem.get_plan_notes() == ["Craft drill then place on iron-ore"]
        assert pol.last_decision_meta is not None
        assert pol.last_decision_meta["candidate_constrained"] is True
        assert pol.last_decision_meta["selected_candidate_index"] == drill_idx
        assert "LEGAL CANDIDATE ACTIONS" in srv.chat_requests[0]["messages"][1]["content"]

    # 3. Hybrid Clef2OpenAIPolicy: S2 constrained plan_note reflows into next step Clef-2 S1 request!
    step_mode = {"s1_conf": 0.30}

    def s1_handler(req: dict[str, Any]) -> dict[str, Any]:
        keys = list(req["questions"]["next_action"]["criteria"].keys())
        p0 = step_mode["s1_conf"]
        probs = {k: (p0 if k == keys[0] else (1.0 - p0) / max(1, len(keys) - 1)) for k in keys}
        return make_systemone_response(req, next_action_probs=probs, stuck_prob=0.05)

    def s2_constrained_handler(_req: dict[str, Any]) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "message": {
                        "content": f'{{"candidate_index": {drill_idx}, "plan_note": "Place burner-mining-drill on iron-ore"}}'
                    }
                }
            ],
            "usage": {"prompt_tokens": 250, "completion_tokens": 20},
        }

    with MockSystemOneServer(systemone_handler=s1_handler) as s1_srv, MockSystemOneServer(
        chat_handler=s2_constrained_handler
    ) as s2_srv:
        mem_h = PersistentEntityRegistryMemory(window_size=4)
        mem_h.reset(st, goal="Build and place burner-mining-drill")
        hyb = Clef2OpenAIPolicy(
            Clef2PolicyConfig(
                base_url=s2_srv.base_url,
                model="Qwen/Qwen4-35B-A3B",
                systemone_base_url=s1_srv.base_url,
                systemone_model="Cloudflare/clef-2",
                use_systemone=True,
                systemone_mode="hybrid",
                confidence_threshold=0.55,
                candidate_constrained=True,
                enable_thinking=False,
            )
        )
        # Step 0: S1 low confidence -> escalates to Constrained S2 -> adds plan_note
        act0 = hyb.select_action(st, 0, [], memory=mem_h)
        assert act0["cmd"] == "craft" and act0["recipe"] == "burner-mining-drill"
        assert hyb.last_decision_meta["candidate_constrained"] is True
        assert hyb.last_decision_meta["plan_note"] == "Place burner-mining-drill on iron-ore"
        assert mem_h.get_plan_notes() == ["Place burner-mining-drill on iron-ore"]

        # Step 1: S1 high confidence -> receives plan_note inside b_dynamic.memory.plan_notes!
        step_mode["s1_conf"] = 0.92
        st_next = _sample_state(inv={"burner-mining-drill": 1})
        act1 = hyb.select_action(st_next, 1, [], memory=mem_h)
        assert act1 is not None
        assert len(s1_srv.systemone_requests) == 2
        s1_req_step1 = s1_srv.systemone_requests[1]
        assert s1_req_step1["state"]["b_dynamic"]["memory"]["plan_notes"] == [
            "Place burner-mining-drill on iron-ore"
        ]
        assert len(s2_srv.chat_requests) == 1


def test_freeplay_drill_strict_spec_and_cli() -> None:
    spec = build_task_spec("freeplay_drill_strict", seed=12345, max_steps=45)
    assert spec.name == "freeplay_drill_strict"
    assert spec.max_steps == 45

    # Having 15 iron-plates and a drill in inventory MUST NOT satisfy strict stop condition
    s_plates_only = _sample_state(inv={"iron-plate": 15, "burner-mining-drill": 1}, entities=[])
    s_plates_only["production_stats"] = {"produced": {"iron-plate": 15, "burner-mining-drill": 1}}
    assert spec.stop_condition(s_plates_only) is False

    # Only actually placing burner-mining-drill on the map satisfies stop condition
    s_placed = _sample_state(
        inv={},
        entities=[
            {"unit_number": 55, "name": "burner-mining-drill", "type": "mining-drill", "position": {"x": 4.0, "y": 0.0}}
        ],
    )
    assert spec.stop_condition(s_placed) is True

    mem = build_memory("persistent_registry")
    assert isinstance(mem, PersistentEntityRegistryMemory)

    ns = parse_args([
        "--task", "freeplay_drill_strict",
        "--memories", "persistent_registry",
        "--candidate-constrained",
    ])
    assert ns.task == "freeplay_drill_strict"
    assert ns.memories == "persistent_registry"
    assert ns.candidate_constrained is True


