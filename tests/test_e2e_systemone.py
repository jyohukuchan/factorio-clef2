"""Real Factorio 2.1.25 Headless CPU-only E2E tests with local Mock `/v1/systemone` server & ab_bench CLI."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from factorio_clef2 import (
    AgentRunner,
    Clef2PolicyConfig,
    Clef2SystemOnePolicy,
    CompactJsonFormatter,
    FactorioEnv,
    FactorioEnvConfig,
    MockSystemOneServer,
    SummaryScratchpadMemory,
    heuristic_factorio_systemone_handler,
    validate_systemone_request,
)
from factorio_clef2.ab_bench import main as ab_bench_main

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


def _assert_prefix_cache_invariance(requests: list[dict[str, Any]]) -> None:
    assert len(requests) >= 2
    prefixes: list[str] = []
    for req in requests:
        validate_systemone_request(req)
        assert set(req.keys()) == {"model", "state", "questions"}
        assert set(req["state"].keys()) == {"a_static", "b_dynamic"}
        rendered = json.dumps(req["state"], ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        assert rendered.startswith('{"a_static":')
        prefixes.append(rendered.split(',"b_dynamic":', 1)[0])
    assert len(set(prefixes)) == 1, "a_static prefix drifted across steps!"


def test_e2e_mock_systemone_freeplay_seed12345_smelt_pure_system1(tmp_path: Path) -> None:
    """Real Factorio 2.1.25 fixed seed=12345 iron-plate smelting via Pure System 1 (0 output tokens)."""
    with MockSystemOneServer() as srv:
        policy = Clef2SystemOnePolicy(
            Clef2PolicyConfig(
                base_url=srv.base_url,
                model="Cloudflare/clef-2",
                systemone_mode="system1",
                goal="Bootstrap smelting and produce iron-plate.",
                max_candidates=16,
            ),
            formatter=CompactJsonFormatter(),
        )
        cfg = FactorioEnvConfig(
            mode="freeplay",
            seed=12345,
            starting_items="none",
            enable_recycler=False,
            pause_when_idle=True,
            game_speed=4.0,
        )
        with FactorioEnv(cfg) as env:
            runner = AgentRunner(
                env,
                policy,
                formatter=CompactJsonFormatter(),
                memory=SummaryScratchpadMemory(window_size=4),
                goal=policy.config.goal,
                max_steps=20,
                stop_condition=lambda s: s["agent"]["inventory"].get("iron-plate", 0) >= 1,
            )
            traj = runner.run(
                reset=True,
                save_trajectory_path=_trajectory_dir(tmp_path) / "e2e_systemone_freeplay_seed12345_pure.json",
            )

        assert traj["termination_reason"] == "stop_condition_met", traj["metrics"]
        m = traj["metrics"]
        assert m["action_success_rate"] == 1.0
        assert m["error_rate"] == 0.0
        assert m["final_inventory"].get("iron-plate", 0) >= 1
        assert m["production_stats"]["produced"].get("iron-plate", 0) >= 1
        assert m["chat_calls"] == 0
        assert m["systemone_calls"] == m["steps_executed"]
        assert m["system1_accepts"] == m["steps_executed"]
        assert m["system2_fallbacks"] == 0
        assert m["systemone_output_tokens"] == 0
        assert m["total_output_tokens"] == 0
        assert m["systemone_input_tokens"] > 0
        assert len(srv.chat_requests) == 0
        _assert_prefix_cache_invariance(srv.systemone_requests)

    _assert_no_lingering_factorio()


def test_e2e_mock_systemone_freeplay_seed12345_hybrid_fallback(tmp_path: Path) -> None:
    """Real Factorio 2.1.25 fixed seed=12345 smelting exercising both low-confidence and stuck System 2 fallbacks."""
    step_counter = {"n": 0}

    def hybrid_s1_handler(req: dict[str, Any]) -> dict[str, Any]:
        idx = step_counter["n"]
        step_counter["n"] += 1
        if idx == 2:
            # Force low-confidence escalation to System 2
            return heuristic_factorio_systemone_handler(req, confidence=0.35, stuck_prob=0.05)
        if idx == 4:
            # Force stuck_or_looping escalation to System 2 despite high action confidence
            return heuristic_factorio_systemone_handler(req, confidence=0.92, stuck_prob=0.88)
        return heuristic_factorio_systemone_handler(req, confidence=0.92, stuck_prob=0.04)

    with MockSystemOneServer(systemone_handler=hybrid_s1_handler) as srv:
        policy = Clef2SystemOnePolicy(
            Clef2PolicyConfig(
                base_url=srv.base_url,
                model="Qwen/Qwen4-35B-A3B",
                systemone_model="Cloudflare/clef-2",
                systemone_mode="hybrid",
                confidence_threshold=0.60,
                stuck_threshold=0.70,
                goal="Bootstrap smelting and produce iron-plate.",
                max_candidates=16,
            ),
            formatter=CompactJsonFormatter(),
        )
        cfg = FactorioEnvConfig(
            mode="freeplay",
            seed=12345,
            starting_items="none",
            enable_recycler=False,
            pause_when_idle=True,
            game_speed=4.0,
        )
        with FactorioEnv(cfg) as env:
            runner = AgentRunner(
                env,
                policy,
                formatter=CompactJsonFormatter(),
                memory=SummaryScratchpadMemory(window_size=4),
                goal=policy.config.goal,
                max_steps=20,
                stop_condition=lambda s: s["agent"]["inventory"].get("iron-plate", 0) >= 1,
            )
            traj = runner.run(
                reset=True,
                save_trajectory_path=_trajectory_dir(tmp_path) / "e2e_systemone_freeplay_seed12345_hybrid.json",
            )

        assert traj["termination_reason"] == "stop_condition_met", traj["metrics"]
        m = traj["metrics"]
        assert m["action_success_rate"] == 1.0
        assert m["final_inventory"].get("iron-plate", 0) >= 1
        assert m["system1_accepts"] >= 5
        assert m["system2_fallbacks"] == 2
        assert m["chat_calls"] == 2
        assert m["stuck_detections"] == 1
        assert m["systemone_output_tokens"] == 0
        assert m["chat_output_tokens"] > 0

        # Confirm SYSTEMONE_JUDGMENT was injected for both fallback reasons
        reasons = []
        for creq in srv.chat_requests:
            content = creq["messages"][-1]["content"]
            assert "SYSTEMONE_JUDGMENT:" in content
            j = json.loads(content.split("SYSTEMONE_JUDGMENT:", 1)[1])
            reasons.append(j["fallback_reason"])
        assert reasons == ["low_confidence", "stuck_or_looping"]
        _assert_prefix_cache_invariance(srv.systemone_requests)

    _assert_no_lingering_factorio()


def test_e2e_mock_systemone_base_supply_completion(tmp_path: Path) -> None:
    """Real Factorio 2.1.25 `base/supply` Level 1 completion (15 stone delivered) via Pure System 1."""
    with MockSystemOneServer() as srv:
        policy = Clef2SystemOnePolicy(
            Clef2PolicyConfig(
                base_url=srv.base_url,
                model="Cloudflare/clef-2",
                systemone_mode="system1",
                goal="Mine required stone and deliver 15 stone to the red delivery chests.",
                max_candidates=16,
            ),
            formatter=CompactJsonFormatter(),
        )
        cfg = FactorioEnvConfig(
            mode="scenario",
            scenario="base/supply",
            starting_items="scenario",
            enable_recycler=False,
            pause_when_idle=True,
            game_speed=4.0,
        )
        with FactorioEnv(cfg) as env:
            runner = AgentRunner(
                env,
                policy,
                formatter=CompactJsonFormatter(),
                memory=SummaryScratchpadMemory(window_size=4),
                goal=policy.config.goal,
                max_steps=25,
                stop_condition=lambda s: (
                    int((s.get("scenario_info") or {}).get("level") or 1) >= 2
                    or int(((s.get("scenario_info") or {}).get("delivered") or {}).get("stone", 0)) >= 15
                ),
            )
            traj = runner.run(
                reset=True,
                save_trajectory_path=_trajectory_dir(tmp_path) / "e2e_systemone_base_supply.json",
            )

        assert traj["termination_reason"] == "stop_condition_met", traj["metrics"]
        m = traj["metrics"]
        assert m["action_success_rate"] == 1.0
        assert m["chat_calls"] == 0
        assert m["systemone_output_tokens"] == 0
        assert m["total_output_tokens"] == 0
        final_sc = traj["final_state"]["scenario"]
        assert final_sc.get("level", 1) >= 2 or (final_sc.get("delivered") or {}).get("stone", 0) >= 15
        _assert_prefix_cache_invariance(srv.systemone_requests)

    _assert_no_lingering_factorio()


def test_e2e_ab_bench_cli_fixed_seed12345(tmp_path: Path) -> None:
    """Run ab_bench CLI on fixed seed=12345 comparing Pure System1, Hybrid, and Chat policies."""
    out_json = tmp_path / "ab_report.json"
    out_md = tmp_path / "ab_report.md"
    traj_dir = tmp_path / "trajs"

    rc = ab_bench_main(
        [
            "--task",
            "freeplay_smelt",
            "--seed",
            "12345",
            "--max-steps",
            "20",
            "--game-speed",
            "4.0",
            "--policies",
            "clef2_system1,clef2_hybrid,openai_chat",
            "--formatters",
            "compact_json",
            "--memories",
            "summary_scratchpad",
            "--mock-server",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--save-trajectories-dir",
            str(traj_dir),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    assert out_md.is_file()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    by_label = {r["label"]: r for r in report["results"]}
    assert set(by_label.keys()) == {"clef2_system1", "clef2_hybrid", "openai_chat"}
    for label, row in by_label.items():
        assert row["goal_reached"] is True, f"{label} did not reach goal: {row}"
        assert "smelted_iron_plate" in row["milestones"]
        assert row["error_rate"] == 0.0

    assert by_label["clef2_system1"]["output_tokens"] == 0
    assert by_label["clef2_system1"]["chat_calls"] == 0
    assert by_label["openai_chat"]["systemone_calls"] == 0
    assert by_label["openai_chat"]["output_tokens"] > 0

    md_text = out_md.read_text(encoding="utf-8")
    assert "| Variant |" in md_text
    assert "clef2_system1" in md_text
    assert "openai_chat" in md_text

    _assert_no_lingering_factorio()
