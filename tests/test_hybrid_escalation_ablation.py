"""CPU-only unit and mock-server E2E tests for Factorio Hybrid escalation ablation (A-423).

Verifies:
1. Pattern A (`hybrid_v3_no_margin_conf04`): `low_margin` disabled (`0.0`), `low_confidence < 0.40`,
   `stuck_or_looping` safety valve active (`0.70`).
2. Pattern B (`hybrid_v3_need_system2_only`): `low_confidence` & `low_margin` disabled (`0.0`),
   explicit Clef-2 `need_system2` (`noul`) question drives S1->S2 escalation, `stuck_or_looping` active.
3. Strict backward compatibility: default `enable_need_system2=False` produces byte-identical
   `/v1/systemone` request JSON without `"need_system2"`.
4. Mock HTTP server (`MockSystemOneServer`) `need_system2` probability injection & candidate-constrained
   System 2 response handling.
5. `ab_bench.py` preset registry, CLI args, first-half -> second-half S2 escalation rates,
   reason breakdown (`low_confidence`, `low_margin`, `need_system2`, `stuck_or_looping`),
   `game_seconds` / `wall_seconds`, and campaign summary JSON/Markdown aggregation.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from factorio_clef2.ab_bench import (
    HYBRID_ESCALATION_ABLATION_VARIANTS,
    VARIANT_PRESETS,
    build_formatter,
    build_hybrid_escalation_ablation_variants,
    build_memory,
    build_policy,
    build_task_spec,
    build_variant_preset,
    expand_variant_preset_names,
    format_campaign_summary_markdown,
    format_markdown_table,
    main as ab_bench_main,
    parse_args,
    summarize_campaign,
    summarize_trajectory,
)
from factorio_clef2.candidates import CandidateActionGenerator
from factorio_clef2.mock_server import MockSystemOneServer, make_systemone_response
from factorio_clef2.runner import (
    AgentRunner,
    Clef2PolicyConfig,
    Clef2SystemOnePolicy,
    CompactJsonFormatter,
    SYSTEMONE_NEED_SYSTEM2_CRITERIA,
    SlidingWindowMemory,
    build_systemone_request,
    compact_state_for_prompt,
    parse_systemone_response,
    validate_systemone_request,
)


def _sample_state(
    *,
    tick: int = 120,
    inv: dict[str, int] | None = None,
    produced: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "tick": tick,
        "surface": "nauvis",
        "scenario_info": {"mode": "freeplay", "scenario": "base/freeplay"},
        "agent": {
            "initialized": True,
            "position": {"x": 0.0, "y": 0.0},
            "health": 250.0,
            "inventory": dict(inv or {"stone": 2, "coal": 1}),
            "crafting_queue_size": 0,
        },
        "nearby_resources": [
            {
                "name": "stone",
                "nearest": {"x": 5.0, "y": 0.0},
                "center": {"x": 6.0, "y": 0.0},
                "total_amount": 5000,
            },
            {
                "name": "iron-ore",
                "nearest": {"x": -6.0, "y": 2.0},
                "center": {"x": -8.0, "y": 2.0},
                "total_amount": 12000,
            },
            {
                "name": "coal",
                "nearest": {"x": 2.0, "y": 8.0},
                "center": {"x": 2.0, "y": 10.0},
                "total_amount": 9000,
            },
        ],
        "nearby_entities": [],
        "production_stats": {"produced": dict(produced or {"stone": 2}), "consumed": {}},
        "research": {"current": None, "progress": 0.0},
        "last_action_result": None,
    }


def _make_controlled_s1_response(
    req: dict[str, Any],
    *,
    top1_prob: float,
    margin: float,
    stuck_prob: float = 0.05,
    need_system2_prob: float | None = None,
) -> dict[str, Any]:
    """Build a valid `/v1/systemone` response with exact `confidence` and `top1_top2_margin`."""
    keys = list(req["questions"]["next_action"]["criteria"].keys())
    assert len(keys) >= 2, "Need at least 2 candidates to control margin"
    top2_prob = max(0.0, round(top1_prob - margin, 4))
    probs = {k: 0.0 for k in keys}
    probs[keys[0]] = round(top1_prob, 4)
    probs[keys[1]] = top2_prob

    resp = make_systemone_response(
        req,
        next_action_probs={keys[0]: 1.0},
        phase_choice="gather_raw",
        stuck_prob=stuck_prob,
        need_system2_prob=need_system2_prob,
        progress_level=0,
    )
    resp["answers"]["next_action"]["choice"] = keys[0]
    resp["answers"]["next_action"]["confidence"] = round(top1_prob, 4)
    resp["answers"]["next_action"]["probabilities"] = probs
    return resp


def _chat_candidate_ok(idx: int = 0, note: str = "s2_plan") -> dict[str, Any]:
    content = json.dumps({"candidate_index": idx, "plan_note": note})
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "Qwen/Qwen4-35B-A3B",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 200, "completion_tokens": 45, "total_tokens": 245},
    }


def test_default_systemone_payload_invariance_and_need_system2_schema() -> None:
    st = _sample_state()
    mem = SlidingWindowMemory()
    mem.reset(st, goal="Smelt iron-plate")
    cands = CandidateActionGenerator(max_candidates=16).generate(st, goal="Smelt iron-plate")
    digest = compact_state_for_prompt(st)
    mem_view = mem.render_for_prompt()

    req_default = build_systemone_request(
        model="Cloudflare/clef-2",
        goal="Smelt iron-plate",
        step_idx=0,
        observation_digest=digest,
        memory_view=mem_view,
        candidate_set=cands,
    )
    req_disabled = build_systemone_request(
        model="Cloudflare/clef-2",
        goal="Smelt iron-plate",
        step_idx=0,
        observation_digest=digest,
        memory_view=mem_view,
        candidate_set=cands,
        enable_need_system2=False,
    )

    bytes_default = json.dumps(req_default, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    bytes_disabled = json.dumps(req_disabled, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert bytes_default == bytes_disabled
    assert set(req_default["questions"].keys()) == {
        "next_action",
        "phase",
        "stuck_or_looping",
        "plan_progress",
    }
    assert "need_system2" not in req_default["questions"]

    req_enabled = build_systemone_request(
        model="Cloudflare/clef-2",
        goal="Smelt iron-plate",
        step_idx=0,
        observation_digest=digest,
        memory_view=mem_view,
        candidate_set=cands,
        enable_need_system2=True,
    )
    validate_systemone_request(req_enabled)
    assert req_enabled["state"] == req_default["state"]
    assert set(req_enabled["questions"].keys()) == {
        "next_action",
        "phase",
        "stuck_or_looping",
        "plan_progress",
        "need_system2",
    }
    q_ns2 = req_enabled["questions"]["need_system2"]
    assert q_ns2["type"] == "noul"
    assert q_ns2["criteria"] == SYSTEMONE_NEED_SYSTEM2_CRITERIA
    assert set(q_ns2["criteria"].keys()) == {"true", "false"}

    # Parsing response without need_system2 returns None / False
    resp_no_ns2 = make_systemone_response(req_default, next_action_probs={"c0": 0.9}, stuck_prob=0.1)
    assert "need_system2" not in resp_no_ns2["answers"]
    j_none = parse_systemone_response(resp_no_ns2, cands)
    assert j_none.need_system2_probability is None
    assert j_none.needs_system2 is False
    assert "need_system2" not in j_none.to_dict(decision_source="system1")

    # Parsing response with invalid need_system2 probability raises ValueError
    resp_bad = make_systemone_response(
        req_enabled, next_action_probs={"c0": 0.9}, stuck_prob=0.1, need_system2_prob=0.5
    )
    resp_bad["answers"]["need_system2"]["noul"] = 1.25
    with pytest.raises(ValueError, match="need_system2"):
        parse_systemone_response(resp_bad, cands)

    # Config threshold validation
    for bad_thresh in (-0.01, 1.01, float("nan"), True):
        with pytest.raises(ValueError, match="need_system2_threshold"):
            Clef2PolicyConfig(need_system2_threshold=bad_thresh)  # type: ignore[arg-type]


def test_pattern_a_no_margin_conf04_escalation_gate() -> None:
    st = _sample_state()
    mem = SlidingWindowMemory()
    mem.reset(st, goal="Bootstrap smelting")

    cfg = Clef2PolicyConfig(
        model="Qwen/Qwen4-35B-A3B",
        systemone_model="Cloudflare/clef-2",
        use_systemone=True,
        systemone_mode="hybrid",
        confidence_threshold=0.40,
        confidence_margin_threshold=0.0,
        stuck_threshold=0.70,
        enable_need_system2=False,
        candidate_constrained=True,
    )
    policy = Clef2SystemOnePolicy(cfg)

    case_params: dict[str, float] = {"conf": 0.45, "margin": 0.01, "stuck": 0.10}
    seen_s1_reqs: list[dict[str, Any]] = []

    def fake_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if path == cfg.systemone_path:
            seen_s1_reqs.append(payload)
            return _make_controlled_s1_response(
                payload,
                top1_prob=case_params["conf"],
                margin=case_params["margin"],
                stuck_prob=case_params["stuck"],
            )
        return _chat_candidate_ok(0, "pattern_a_s2")

    policy._post_json = fake_post  # type: ignore[method-assign]

    # Case 1: margin=0.01, conf=0.45 -> S1 accepted (no low_margin escalation!)
    act1 = policy.select_action(st, 0, [], memory=mem)
    assert act1 is not None
    assert "need_system2" not in seen_s1_reqs[-1]["questions"]
    assert policy.chat_calls == 0
    assert policy.system1_accepts == 1
    assert policy.system2_fallbacks == 0
    meta1 = policy.last_decision_meta
    assert meta1 is not None
    assert meta1["decision_source"] == "system1"
    gate1 = meta1["escalation_gate"]
    assert gate1["escalated"] is False
    assert gate1["reason"] is None
    assert gate1["confidence_threshold"] == 0.40
    assert gate1["confidence_margin_threshold"] == 0.0
    assert gate1["enable_need_system2"] is False
    assert gate1["need_system2_prob"] is None
    assert gate1["needs_system2"] is False

    # Case 2: margin=0.01, conf=0.39 -> S2 fallback ONLY with low_confidence (never low_margin)
    case_params.update({"conf": 0.39, "margin": 0.01, "stuck": 0.10})
    act2 = policy.select_action(st, 1, [], memory=mem)
    assert act2 is not None
    assert policy.chat_calls == 1
    assert policy.system2_fallbacks == 1
    meta2 = policy.last_decision_meta
    assert meta2 is not None
    assert meta2["decision_source"] == "system2_fallback"
    assert meta2["fallback_reason"] == "low_confidence"
    assert "low_margin" not in meta2["fallback_reason"]
    assert meta2["escalation_gate"]["escalated"] is True
    assert meta2["escalation_gate"]["reason"] == "low_confidence"

    # Case 3: margin=0.01, conf=0.45, stuck=0.80 -> stuck_or_looping safety valve
    case_params.update({"conf": 0.45, "margin": 0.01, "stuck": 0.80})
    act3 = policy.select_action(st, 2, [], memory=mem)
    assert act3 is not None
    assert policy.chat_calls == 2
    assert policy.system2_fallbacks == 2
    meta3 = policy.last_decision_meta
    assert meta3 is not None
    assert meta3["fallback_reason"] == "stuck_or_looping"
    assert meta3["escalation_gate"]["is_stuck"] is True
    assert meta3["escalation_gate"]["reason"] == "stuck_or_looping"


def test_pattern_b_need_system2_only_escalation_gate() -> None:
    st = _sample_state()
    mem = SlidingWindowMemory()
    mem.reset(st, goal="Plan multi-step factory layout")

    cfg = Clef2PolicyConfig(
        model="Qwen/Qwen4-35B-A3B",
        systemone_model="Cloudflare/clef-2",
        use_systemone=True,
        systemone_mode="hybrid",
        confidence_threshold=0.0,
        confidence_margin_threshold=0.0,
        stuck_threshold=0.70,
        enable_need_system2=True,
        need_system2_threshold=0.50,
        candidate_constrained=True,
    )
    policy = Clef2SystemOnePolicy(cfg)

    case_params: dict[str, float] = {
        "conf": 0.10,
        "margin": 0.01,
        "need_s2": 0.20,
        "stuck": 0.10,
    }
    seen_s1_reqs: list[dict[str, Any]] = []

    def fake_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if path == cfg.systemone_path:
            seen_s1_reqs.append(payload)
            return _make_controlled_s1_response(
                payload,
                top1_prob=case_params["conf"],
                margin=case_params["margin"],
                stuck_prob=case_params["stuck"],
                need_system2_prob=case_params["need_s2"],
            )
        return _chat_candidate_ok(0, "pattern_b_s2")

    policy._post_json = fake_post  # type: ignore[method-assign]

    # Case 1: conf=0.10, margin=0.01, need_system2_prob=0.20, stuck=0.10 -> S1 accepts!
    act1 = policy.select_action(st, 0, [], memory=mem)
    assert act1 is not None
    assert "need_system2" in seen_s1_reqs[-1]["questions"]
    assert seen_s1_reqs[-1]["questions"]["need_system2"]["type"] == "noul"
    assert policy.chat_calls == 0
    assert policy.system1_accepts == 1
    meta1 = policy.last_decision_meta
    assert meta1 is not None
    assert meta1["decision_source"] == "system1"
    gate1 = meta1["escalation_gate"]
    assert gate1["enable_need_system2"] is True
    assert gate1["need_system2_prob"] == 0.2
    assert gate1["need_system2_threshold"] == 0.5
    assert gate1["needs_system2"] is False
    assert gate1["escalated"] is False

    # Case 2: need_system2_prob=0.60, stuck=0.10 -> S2 fallback with fallback_reason="need_system2"
    case_params.update({"conf": 0.10, "margin": 0.01, "need_s2": 0.60, "stuck": 0.10})
    act2 = policy.select_action(st, 1, [], memory=mem)
    assert act2 is not None
    assert policy.chat_calls == 1
    assert policy.system2_fallbacks == 1
    meta2 = policy.last_decision_meta
    assert meta2 is not None
    assert meta2["decision_source"] == "system2_fallback"
    assert meta2["fallback_reason"] == "need_system2"
    assert meta2["needs_system2"] is True
    assert meta2["need_system2_prob"] == 0.6
    gate2 = meta2["escalation_gate"]
    assert gate2["needs_system2"] is True
    assert gate2["need_system2_prob"] == 0.6
    assert gate2["escalated"] is True
    assert gate2["reason"] == "need_system2"

    # Case 3: need_system2_prob=0.20, stuck=0.80 -> stuck_or_looping safety valve
    case_params.update({"conf": 0.10, "margin": 0.01, "need_s2": 0.20, "stuck": 0.80})
    act3 = policy.select_action(st, 2, [], memory=mem)
    assert act3 is not None
    assert policy.chat_calls == 2
    meta3 = policy.last_decision_meta
    assert meta3 is not None
    assert meta3["fallback_reason"] == "stuck_or_looping"
    assert meta3["escalation_gate"]["is_stuck"] is True
    assert meta3["escalation_gate"]["needs_system2"] is False

    # Case 4: need_system2_prob=0.60, stuck=0.80 -> need_system2_and_stuck
    case_params.update({"conf": 0.10, "margin": 0.01, "need_s2": 0.60, "stuck": 0.80})
    act4 = policy.select_action(st, 3, [], memory=mem)
    assert act4 is not None
    assert policy.chat_calls == 3
    meta4 = policy.last_decision_meta
    assert meta4 is not None
    assert meta4["fallback_reason"] == "need_system2_and_stuck"
    assert meta4["escalation_gate"]["needs_system2"] is True
    assert meta4["escalation_gate"]["is_stuck"] is True


def test_ab_bench_variant_presets_and_cli_parsing() -> None:
    assert set(HYBRID_ESCALATION_ABLATION_VARIANTS) == {
        "hybrid_v3_think_soft",
        "hybrid_v3_no_margin_conf04",
        "hybrid_v3_need_system2_only",
    }
    assert expand_variant_preset_names(["hybrid_escalation_ablation"]) == list(
        HYBRID_ESCALATION_ABLATION_VARIANTS
    )
    assert all(k in VARIANT_PRESETS for k in HYBRID_ESCALATION_ABLATION_VARIANTS)

    variants = build_hybrid_escalation_ablation_variants(
        base_url="http://127.0.0.1:8000",
        systemone_base_url="http://127.0.0.1:8001",
    )
    by_label = {v.label: v for v in variants}

    v_base = by_label["hybrid_v3_think_soft"]
    assert v_base.confidence_threshold == 0.55
    assert v_base.confidence_margin_threshold == 0.15
    assert v_base.stuck_threshold == 0.70
    assert v_base.enable_need_system2 is False
    assert v_base.max_tokens == 2048
    assert v_base.reasoning_close_mode == "soft"

    v_a = by_label["hybrid_v3_no_margin_conf04"]
    assert v_a.confidence_threshold == 0.40
    assert v_a.confidence_margin_threshold == 0.0
    assert v_a.stuck_threshold == 0.70
    assert v_a.enable_need_system2 is False

    v_b = by_label["hybrid_v3_need_system2_only"]
    assert v_b.confidence_threshold == 0.0
    assert v_b.confidence_margin_threshold == 0.0
    assert v_b.stuck_threshold == 0.70
    assert v_b.enable_need_system2 is True
    assert v_b.need_system2_threshold == 0.50

    task = build_task_spec("freeplay_smelt", seed=12345, max_steps=10)
    pol_b = build_policy(v_b, task, build_formatter(v_b.formatter_type))
    assert isinstance(pol_b, Clef2SystemOnePolicy)
    assert pol_b.config.enable_need_system2 is True
    assert pol_b.config.need_system2_threshold == 0.50
    assert pol_b.config.confidence_threshold == 0.0
    assert pol_b.config.confidence_margin_threshold == 0.0

    # Custom threshold override
    v_b_custom = build_variant_preset("hybrid_v3_need_system2_only", need_system2_threshold=0.65)
    assert v_b_custom.need_system2_threshold == 0.65

    # Unknown preset fails cleanly
    with pytest.raises(ValueError, match="Unknown variant preset"):
        expand_variant_preset_names(["nonexistent_variant"])

    # CLI flags
    ns = parse_args(
        [
            "--task",
            "freeplay_red_science",
            "--variants",
            "hybrid_v3_think_soft,hybrid_v3_no_margin_conf04,hybrid_v3_need_system2_only",
            "--need-system2-threshold",
            "0.55",
            "--campaign-dir",
            "/tmp/example_ablation_out",
        ]
    )
    assert ns.variants == "hybrid_v3_think_soft,hybrid_v3_no_margin_conf04,hybrid_v3_need_system2_only"
    assert ns.need_system2_threshold == 0.55
    assert ns._need_system2_threshold_explicit is True
    assert ns.campaign_dir == "/tmp/example_ablation_out"


class _FakeCpuFactorioEnv:
    """Minimal CPU-only FactorioEnv stub for deterministic HTTP MockSystemOneServer E2E tests."""

    def __init__(self, *, seed: int = 12345, ticks_per_step: int = 120) -> None:
        self.config = type(
            "FakeEnvCfg",
            (),
            {
                "mode": "freeplay",
                "scenario": "base/freeplay",
                "seed": seed,
                "starting_items": "none",
                "pause_when_idle": True,
                "game_speed": 4.0,
            },
        )()
        self._ticks_per_step = ticks_per_step
        self._tick = 0
        self._step_count = 0
        self._stone = 0

    def reset(self) -> dict[str, Any]:
        self._tick = 0
        self._step_count = 0
        self._stone = 0
        return self.get_state()

    def get_state(self) -> dict[str, Any]:
        return _sample_state(
            tick=self._tick,
            inv={"stone": self._stone, "coal": 1},
            produced={"stone": self._stone},
        )

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        self._step_count += 1
        self._tick += self._ticks_per_step
        self._stone += 2
        next_state = self.get_state()
        info = {
            "action": dict(action),
            "action_response": {"ok": True, "accepted": True},
            "action_result": {"ok": True, "reason": "completed"},
            "wall_seconds": 0.01,
            "wall_timeout": False,
        }
        return next_state, info

    def close(self) -> None:
        return

    def __enter__(self) -> "_FakeCpuFactorioEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def test_mock_server_http_need_system2_injection_and_ablation_e2e_summary(tmp_path: Path) -> None:
    """End-to-end CPU-only HTTP verification across all 3 hybrid variants with first->second half metrics."""
    # 1. Verify MockSystemOneServer static & callable need_system2_prob injection over HTTP
    with MockSystemOneServer(need_system2_prob=0.73) as srv_static:
        st0 = _sample_state()
        mem0 = SlidingWindowMemory()
        mem0.reset(st0, goal="Smelt iron-plate")
        cands0 = CandidateActionGenerator(max_candidates=8).generate(st0, goal="Smelt iron-plate")
        req_ns2 = build_systemone_request(
            model="Cloudflare/clef-2",
            goal="Smelt iron-plate",
            step_idx=0,
            observation_digest=compact_state_for_prompt(st0),
            memory_view=mem0.render_for_prompt(),
            candidate_set=cands0,
            enable_need_system2=True,
        )
        http_req = urllib.request.Request(
            f"{srv_static.base_url}/v1/systemone",
            data=json.dumps(req_ns2).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(http_req, timeout=5.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert body["answers"]["need_system2"] == {"type": "noul", "noul": 0.73}

        # Dynamic mutation of need_system2_prob to a callable
        srv_static.need_system2_prob = lambda r: 0.18 if r["state"]["b_dynamic"]["step"] == 0 else 0.88
        with urllib.request.urlopen(http_req, timeout=5.0) as resp2:
            body2 = json.loads(resp2.read().decode("utf-8"))
        assert body2["answers"]["need_system2"] == {"type": "noul", "noul": 0.18}

    # 2. Run all 3 ablation variants over HTTP MockSystemOneServer for 6 steps each:
    #    - Steps 0, 1, 2 (1st half): conf=0.38, margin=0.04, need_s2=0.80, stuck=0.05
    #    - Steps 3, 4    (2nd half): conf=0.48, margin=0.04, need_s2=0.15, stuck=0.05
    #    - Step  5       (2nd half): conf=0.48, margin=0.04, need_s2=0.15, stuck=0.85 (safety valve!)
    def scripted_s1_handler(req: dict[str, Any]) -> dict[str, Any]:
        step = int(req["state"]["b_dynamic"]["step"])
        if step < 3:
            return _make_controlled_s1_response(
                req,
                top1_prob=0.38,
                margin=0.04,
                stuck_prob=0.05,
                need_system2_prob=0.80 if "need_system2" in req["questions"] else None,
            )
        if step < 5:
            return _make_controlled_s1_response(
                req,
                top1_prob=0.48,
                margin=0.04,
                stuck_prob=0.05,
                need_system2_prob=0.15 if "need_system2" in req["questions"] else None,
            )
        return _make_controlled_s1_response(
            req,
            top1_prob=0.48,
            margin=0.04,
            stuck_prob=0.85,
            need_system2_prob=0.15 if "need_system2" in req["questions"] else None,
        )

    rows: list[dict[str, Any]] = []
    with MockSystemOneServer(systemone_handler=scripted_s1_handler) as mock_srv:
        task = build_task_spec("freeplay_smelt", seed=12345, max_steps=6)
        variants = build_hybrid_escalation_ablation_variants(
            base_url=mock_srv.base_url,
            systemone_base_url=mock_srv.base_url,
        )
        for v in variants:
            fmt = build_formatter(v.formatter_type)
            mem = build_memory(v.memory_type)
            pol = build_policy(v, task, fmt)
            env = _FakeCpuFactorioEnv(seed=12345, ticks_per_step=120)
            runner = AgentRunner(
                env,  # type: ignore[arg-type]
                pol,
                formatter=fmt,
                memory=mem,
                goal=task.goal,
                max_steps=6,
                record_replay_snapshots=False,
            )
            traj = runner.run(reset=True, save_trajectory_path=tmp_path / f"{v.label}.json")
            rows.append(summarize_trajectory(v.label, task.name, traj))

        # Ensure baseline & Pattern A never sent need_system2, while Pattern B always did
        assert len(mock_srv.systemone_requests) == 18
        for req in mock_srv.systemone_requests[:12]:
            assert "need_system2" not in req["questions"]
        for req in mock_srv.systemone_requests[12:]:
            assert "need_system2" in req["questions"]

    by_lbl = {r["label"]: r for r in rows}

    # Baseline (`hybrid_v3_think_soft`): 6/6 S2 escalations (100% -> 100%)
    r_base = by_lbl["hybrid_v3_think_soft"]
    assert r_base["steps_executed"] == 6
    assert r_base["elapsed_game_ticks"] == 720
    assert r_base["game_seconds"] == 12.0
    assert r_base["wall_seconds"] >= 0.0
    assert r_base["s2_escalation_rate"] == 1.0
    assert r_base["s2_escalation_first_half_rate"] == 1.0
    assert r_base["s2_escalation_second_half_rate"] == 1.0
    assert r_base["escalation_reason_breakdown"] == {
        "low_confidence": 6,
        "low_margin": 6,
        "need_system2": 0,
        "stuck_or_looping": 1,
    }

    # Pattern A (`hybrid_v3_no_margin_conf04`): 4/6 S2 (1st half 3/3=100% -> 2nd half 1/3=33.3%), 0 low_margin
    r_a = by_lbl["hybrid_v3_no_margin_conf04"]
    assert r_a["system1_accepts"] == 2
    assert r_a["system2_fallbacks"] == 4
    assert r_a["s2_escalation_rate"] == round(4 / 6, 4)
    assert r_a["s2_escalation_first_half_rate"] == 1.0
    assert r_a["s2_escalation_second_half_rate"] == round(1 / 3, 4)
    assert r_a["escalation_reason_breakdown"] == {
        "low_confidence": 3,
        "low_margin": 0,
        "need_system2": 0,
        "stuck_or_looping": 1,
    }
    assert r_a["output_tokens"] < r_base["output_tokens"]

    # Pattern B (`hybrid_v3_need_system2_only`): 4/6 S2 (1st half 3/3=100% -> 2nd half 1/3=33.3%), 0 conf/margin
    r_b = by_lbl["hybrid_v3_need_system2_only"]
    assert r_b["system1_accepts"] == 2
    assert r_b["system2_fallbacks"] == 4
    assert r_b["s2_escalation_rate"] == round(4 / 6, 4)
    assert r_b["s2_escalation_first_half_rate"] == 1.0
    assert r_b["s2_escalation_second_half_rate"] == round(1 / 3, 4)
    assert r_b["escalation_reason_breakdown"] == {
        "low_confidence": 0,
        "low_margin": 0,
        "need_system2": 3,
        "stuck_or_looping": 1,
    }
    assert r_b["output_tokens"] < r_base["output_tokens"]

    # Campaign aggregation & Markdown formatting
    variant_summary = summarize_campaign(rows)
    assert len(variant_summary) == 3
    vs_by_lbl = {v["label"]: v for v in variant_summary}
    assert vs_by_lbl["hybrid_v3_need_system2_only"]["escalation_reason_breakdown"]["need_system2"] == 3
    assert vs_by_lbl["hybrid_v3_need_system2_only"]["s2_escalation_first_half_rate"] == 1.0
    assert vs_by_lbl["hybrid_v3_need_system2_only"]["s2_escalation_second_half_rate"] == round(1 / 3, 4)
    assert vs_by_lbl["hybrid_v3_no_margin_conf04"]["mean_game_seconds"] == 12.0

    md_table = format_markdown_table(rows)
    assert "Ticks (Game s)" in md_table
    assert "Wall (s)" in md_table
    assert "S2 Esc (1st->2nd)" in md_table
    assert "Esc Breakdown (conf/marg/ns2/stuck)" in md_table
    assert "66.7% (100.0%->33.3%)" in md_table
    assert "0/0/3/1" in md_table
    assert "3/0/0/1" in md_table

    md_campaign = format_campaign_summary_markdown(variant_summary)
    assert "Output Tokens (Mean / Total)" in md_campaign
    assert "hybrid_v3_need_system2_only" in md_campaign


def test_ab_bench_cli_campaign_dir_writes_summary_json_and_md(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `ab_bench.main` with `--variants hybrid_escalation_ablation --mock-server --campaign-dir`."""
    import factorio_clef2.ab_bench as ab_mod

    monkeypatch.setattr(
        ab_mod,
        "FactorioEnv",
        lambda cfg: _FakeCpuFactorioEnv(seed=int(cfg.seed), ticks_per_step=120),
    )
    out_dir = tmp_path / "ablation_campaign"
    rc = ab_bench_main(
        [
            "--task",
            "freeplay_smelt",
            "--seed",
            "12345",
            "--max-steps",
            "4",
            "--variants",
            "hybrid_escalation_ablation",
            "--mock-server",
            "--campaign-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    summary_json = out_dir / "campaign_summary.json"
    summary_md = out_dir / "campaign_summary.md"
    assert summary_json.is_file()
    assert summary_md.is_file()

    data = json.loads(summary_json.read_text(encoding="utf-8"))
    labels = [r["label"] for r in data["results"]]
    assert labels == [
        "hybrid_v3_think_soft",
        "hybrid_v3_no_margin_conf04",
        "hybrid_v3_need_system2_only",
    ]
    assert len(data["variant_summary"]) == 3
    for r in data["results"]:
        assert r["steps_executed"] == 4
        assert r["elapsed_game_ticks"] == 480
        assert r["game_seconds"] == 8.0
        assert isinstance(r["wall_seconds"], float)
        assert r["s2_escalation_rate"] is not None
        assert r["s2_escalation_first_half_rate"] is not None
        assert r["s2_escalation_second_half_rate"] is not None
        assert set(r["escalation_reason_breakdown"].keys()) == {
            "low_confidence",
            "low_margin",
            "need_system2",
            "stuck_or_looping",
        }
        assert Path(r["trajectory_path"]).is_file()

    md_text = summary_md.read_text(encoding="utf-8")
    assert "## Variant Escalation & Efficiency Summary" in md_text
    assert "hybrid_v3_think_soft" in md_text
    assert "hybrid_v3_no_margin_conf04" in md_text
    assert "hybrid_v3_need_system2_only" in md_text
    assert "S2 Esc (1st->2nd)" in md_text
    assert "Esc Breakdown (conf/marg/ns2/stuck)" in md_text

