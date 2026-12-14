"""CPU-only unit tests for Factorio Phase 4A:
1. Headless 2D Replay Renderer (self-contained HTML5 Canvas + H.264 MP4)
2. FactorioBench-style AIWorkspace & AIWorkspaceMemory (no harness auto-collection + sandboxed Python)
3. Hybrid v3 integration (Qwen4 S2 tools -> AI notes/coords -> Clef-2 S1 & AI-coord walk candidates)
4. Soft-close & presence_penalty OpenAI/shelf payload construction (never reasoning_budget_tokens)
5. shelf --logit-bias-file generator & strict validator (Clef-2 FIM tokens)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import pytest

from factorio_clef2 import (
    AIWorkspace,
    AIWorkspaceMemory,
    AgentRunner,
    CandidateActionGenerator,
    Clef2OpenAIPolicy,
    Clef2PolicyConfig,
    Clef2SystemOnePolicy,
    OpenAIChatPolicy,
    build_systemone_request,
    detect_fim_special_tokens,
    generate_clef2_fim_logit_bias_file,
    make_systemone_response,
    normalize_trajectory_for_replay,
    parse_workspace_tool_call,
    probe_mp4,
    read_vocab_size,
    render_replay_html,
    render_replay_mp4,
    validate_logit_bias_file,
    write_logit_bias_file,
)
from factorio_clef2.ab_bench import ABVariantSpec, build_memory, build_policy, build_task_spec
from factorio_clef2.replay_renderer import find_ffmpeg_binary, find_ffprobe_binary


def _resolve_clef2_model_dir(tmp_path: Path) -> Path:
    env_dir = os.environ.get("CLEF2_MODEL_DIR")
    if env_dir:
        candidate = Path(env_dir).expanduser()
        if candidate.is_dir():
            return candidate
    # Synthetic Clef-2 tokenizer fixture for portable, self-contained unit tests
    model_dir = tmp_path / "synthetic_clef2_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps({"vocab_size": 248320}), encoding="utf-8"
    )
    (model_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "added_tokens_decoder": {
                    "248060": {"content": "<|fim_prefix|>", "special": True},
                    "248061": {"content": "<|fim_middle|>", "special": True},
                    "248062": {"content": "<|fim_suffix|>", "special": True},
                    "248063": {"content": "<|fim_pad|>", "special": True},
                }
            }
        ),
        encoding="utf-8",
    )
    return model_dir


def _build_legacy_trajectory() -> dict[str, Any]:
    """Synthetic pre-Phase-4A trajectory (no per-step `snapshot`) for backward-compat testing."""
    return {
        "task": "freeplay_drill_strict",
        "variant": "hybrid_v2_registry_constrained",
        "goal": "Place stone-furnace and burner-mining-drill and smelt iron-plate.",
        "termination_reason": "stop_condition_met",
        "initial_state": {
            "tick": 0,
            "agent": {"position": {"x": 0.0, "y": 0.0}, "inventory": {}},
            "nearby_resources": [
                {"name": "stone", "nearest": {"x": 6.0, "y": 2.0}, "center": {"x": 8.0, "y": 3.0}, "total_amount": 25000},
                {"name": "iron-ore", "nearest": {"x": 14.0, "y": 4.0}, "center": {"x": 16.0, "y": 5.0}, "total_amount": 45000},
                {"name": "coal", "nearest": {"x": -12.0, "y": -6.0}, "center": {"x": -14.0, "y": -8.0}, "total_amount": 35000},
            ],
            "nearby_entities": [],
            "production_stats": {"produced": {}, "consumed": {}},
        },
        "steps": [
            {
                "step": 0,
                "tick_before": 0,
                "tick_after": 120,
                "action": {"cmd": "place_entity", "item": "stone-furnace", "x": 4.0, "y": 1.0, "direction": "north"},
                "action_result": {
                    "ok": True,
                    "action_type": "place_entity",
                    "details": {"unit_number": 10, "name": "stone-furnace", "position": {"x": 4.0, "y": 1.0}},
                },
                "position_after": {"x": 2.0, "y": 1.0},
                "inventory_after": {"iron-plate": 9, "stone-furnace": 1},
                "produced_after": {"iron-plate": 9},
            },
            {
                "step": 1,
                "tick_before": 120,
                "tick_after": 240,
                "action": {"cmd": "place_entity", "item": "burner-mining-drill", "x": 14.0, "y": 4.0, "direction": "south"},
                "action_result": {
                    "ok": True,
                    "action_type": "place_entity",
                    "details": {"unit_number": 11, "name": "burner-mining-drill", "position": {"x": 14.0, "y": 4.0}},
                },
                "position_after": {"x": 12.0, "y": 4.0},
                "inventory_after": {"iron-plate": 5},
                "produced_after": {"iron-plate": 9, "burner-mining-drill": 1},
            },
        ],
        "final_state": {
            "tick": 240,
            "agent": {"position": {"x": 12.0, "y": 4.0}, "inventory": {"iron-plate": 5}},
            "nearby_entities": [
                {"unit_number": 10, "name": "stone-furnace", "type": "furnace", "position": {"x": 4.0, "y": 1.0}, "status": "working"},
                {"unit_number": 11, "name": "burner-mining-drill", "type": "mining-drill", "position": {"x": 14.0, "y": 4.0}, "status": "working"},
            ],
            "production_stats": {"produced": {"iron-plate": 9, "burner-mining-drill": 1}, "consumed": {}},
        },
        "memory_summary": {"entity_registry": []},
    }


def _sample_state(
    *,
    tick: int = 120,
    x: float = 0.0,
    y: float = 0.0,
    inv: dict[str, int] | None = None,
    entities: list[dict[str, Any]] | None = None,
    resources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "tick": tick,
        "surface": "nauvis",
        "scenario_info": {"level_name": "freeplay"},
        "agent": {
            "initialized": True,
            "position": {"x": x, "y": y},
            "health": 250.0,
            "reach_distance": 10.0,
            "build_distance": 10.0,
            "inventory": dict(inv or {}),
            "crafting_queue_size": 0,
        },
        "nearby_resources": list(
            resources
            if resources is not None
            else [
                {
                    "name": "iron-ore",
                    "nearest": {"x": 8.5, "y": 2.5},
                    "center": {"x": 12.0, "y": 4.0},
                    "distance": 8.86,
                    "total_amount": 50000,
                },
                {
                    "name": "coal",
                    "nearest": {"x": -45.0, "y": -30.0},
                    "center": {"x": -48.0, "y": -32.0},
                    "distance": 54.08,
                    "total_amount": 80000,
                },
            ]
        ),
        "nearby_entities": list(
            entities
            if entities is not None
            else [
                {
                    "unit_number": 42,
                    "name": "stone-furnace",
                    "type": "furnace",
                    "position": {"x": 3.0, "y": 1.0},
                    "distance": 3.16,
                    "status": "no_fuel",
                    "inventories": {"input": {"iron-ore": 5}},
                }
            ]
        ),
        "production_stats": {"produced": {}, "consumed": {}},
        "research": {"current": None},
    }


# ---------------------------------------------------------------------------
# 1. AIWorkspace & AIWorkspaceMemory (No Auto-Collection + Sandbox Python)
# ---------------------------------------------------------------------------


def test_ai_workspace_memory_never_auto_collects_coords(tmp_path: Path) -> None:
    ws = AIWorkspace(tmp_path / "ws")
    mem = AIWorkspaceMemory(ws, window_size=4)
    st0 = _sample_state(tick=10, x=0.0, y=0.0)
    mem.reset(st0, goal="Smelt iron plates")

    # Harness must NEVER auto-collect entities or resources into coords.json or notes.md!
    assert ws.get_coords() == {}
    assert ws.read_notes() == ""
    assert not hasattr(mem, "get_known_entities")
    assert not hasattr(mem, "get_known_resources")

    st1 = _sample_state(
        tick=200,
        x=4.0,
        y=2.0,
        inv={"iron-ore": 5},
        entities=[
            {
                "unit_number": 99,
                "name": "burner-mining-drill",
                "type": "mining-drill",
                "position": {"x": 10.0, "y": 2.0},
                "status": "no_fuel",
            }
        ],
    )
    mem.record_step(
        {
            "step": 0,
            "tick_before": 10,
            "tick_after": 200,
            "tick_delta": 190,
            "action": {"cmd": "place_entity", "item": "burner-mining-drill", "x": 10.0, "y": 2.0},
            "action_result": {
                "ok": True,
                "details": {"unit_number": 99, "name": "burner-mining-drill", "position": {"x": 10.0, "y": 2.0}},
            },
        },
        st1,
    )
    # Still empty until AI explicitly writes!
    assert ws.get_coords() == {}
    assert ws.read_notes() == ""
    rendered = mem.render_for_prompt()
    assert rendered["memory_mode"] == "ai_workspace"
    assert rendered["ai_coords"] == {}
    assert rendered["ai_notes"] == ""

    # Now AI explicitly writes note & coord
    ws.execute_tool("write_note", {"content": "Plan: feed furnace #42 with coal", "mode": "append"})
    ws.execute_tool(
        "set_coord",
        {"label": "iron_furnace", "x": 3.0, "y": 1.0, "kind": "furnace", "unit_number": 42, "note": "main smelter"},
        step_idx=1,
        tick=200,
    )
    rendered2 = mem.render_for_prompt()
    assert "feed furnace #42" in rendered2["ai_notes"]
    assert "iron_furnace" in rendered2["ai_coords"]
    assert rendered2["ai_coords"]["iron_furnace"]["x"] == 3.0
    assert rendered2["ai_coords"]["iron_furnace"]["unit_number"] == 42

    # Delete coord works
    del_res = ws.execute_tool("delete_coord", {"label": "iron_furnace"})
    assert del_res["ok"] is True and del_res["deleted"] is True
    assert ws.get_coords() == {}


def test_ai_workspace_run_python_factorio_recipes_and_sandbox(tmp_path: Path) -> None:
    ws = AIWorkspace(tmp_path / "ws", python_timeout_s=2.0, python_memory_mb=512)

    # Normal execution using factorio_recipes
    code_ok = """
import factorio_recipes as fr
raw = fr.total_raw_materials("burner-mining-drill", 1)
plan = fr.smelting_plan("iron-plate", 9, furnace_count=2, fuel="coal")
ov = fr.check_grid_overlap([
    {"name": "stone-furnace", "x": 0, "y": 0},
    {"name": "stone-furnace", "x": 1, "y": 0},
])
print("RAW:", raw)
print("TICKS:", plan["wall_ticks"], "COAL:", plan["fuel_items_needed"])
print("OVERLAPS:", ov)
"""
    res = ws.run_python(code_ok)
    assert res.ok is True, res.stderr
    assert res.returncode == 0
    assert res.timed_out is False
    assert "'iron-ore': 9" in res.stdout and "'stone': 5" in res.stdout
    assert "OVERLAPS: [(0, 1)]" in res.stdout

    # Writing inside workspace is allowed
    res_in = ws.run_python('open("sim_out.txt", "w").write("ok123")\nprint(open("sim_out.txt").read())')
    assert res_in.ok is True, res_in.stderr
    assert "ok123" in res_in.stdout
    assert (ws.root_dir / "sim_out.txt").read_text(encoding="utf-8") == "ok123"

    # Writing outside workspace MUST fail
    escape_target = tmp_path / "escaped.txt"
    res_esc = ws.run_python(f'open({str(escape_target)!r}, "w").write("bad")')
    assert res_esc.ok is False
    assert "PermissionError" in res_esc.stderr
    assert not escape_target.exists()

    # Subprocess and socket MUST be blocked
    res_sub = ws.run_python("import subprocess\nprint('should_not_run')")
    assert res_sub.ok is False
    assert "ImportError" in res_sub.stderr

    res_sock = ws.run_python("import socket\nprint('should_not_run')")
    assert res_sock.ok is False
    assert "ImportError" in res_sock.stderr

    # Timeout MUST kill runaway code promptly
    res_to = ws.run_python("while True:\n    pass", timeout_s=0.4)
    assert res_to.ok is False
    assert res_to.timed_out is True

    # Memory limit MUST reject huge allocations
    res_mem = ws.run_python("x = bytearray(700 * 1024 * 1024)\nprint(len(x))")
    assert res_mem.ok is False
    assert "MemoryError" in res_mem.stderr


# ---------------------------------------------------------------------------
# 2. Hybrid v3 (Qwen4 writes workspace -> Clef-2 S1 & AI-coord walk candidates)
# ---------------------------------------------------------------------------


def test_candidate_generator_uses_ai_coords_only_when_enabled() -> None:
    st = _sample_state(x=0.0, y=0.0, entities=[], resources=[])
    ai_coords = {
        "north_furnace": {"x": 42.0, "y": -18.0, "kind": "furnace", "note": "iron smelter"},
        "nearby_box": {"x": 2.0, "y": 1.0, "kind": "chest"},  # within reach -> no walk_to needed
    }
    gen_off = CandidateActionGenerator(max_candidates=16, use_ai_coords=False)
    cset_off = gen_off.generate(st, ai_coords=ai_coords)
    assert not any(c.action.get("cmd") == "walk_to" for c in cset_off.candidates)

    gen_on = CandidateActionGenerator(max_candidates=16, use_ai_coords=True)
    cset_on = gen_on.generate(st, ai_coords=ai_coords)
    walk_cands = [c for c in cset_on.candidates if c.action.get("cmd") == "walk_to"]
    assert len(walk_cands) == 1
    assert walk_cands[0].action["x"] == 42.0
    assert walk_cands[0].action["y"] == -18.0
    assert "AI coord 'north_furnace'" in walk_cands[0].description


def test_parse_workspace_tool_call_variants() -> None:
    # With <think> block + JSON tool call
    res1 = parse_workspace_tool_call(
        '<think>Let me calculate ore needed.</think>\n{"tool": "run_python", "args": {"code": "print(2+2)"}}'
    )
    assert res1 == ("run_python", {"code": "print(2+2)"})

    # Alternate {"tool_call": ...} format
    res2 = parse_workspace_tool_call(
        '{"tool_call": {"name": "set_coord", "arguments": {"label": "coal_patch", "x": 10, "y": -5}}}'
    )
    assert res2 == ("set_coord", {"label": "coal_patch", "x": 10, "y": -5})

    # OpenAI tool_calls format
    res3 = parse_workspace_tool_call(
        "",
        openai_tool_calls=[
            {"type": "function", "function": {"name": "write_note", "arguments": '{"content": "step 1"}'}}
        ],
    )
    assert res3 == ("write_note", {"content": "step 1"})

    # Normal game action is NOT misclassified as a workspace tool
    assert parse_workspace_tool_call('{"cmd": "wait_ticks", "ticks": 60}') is None
    assert parse_workspace_tool_call('{"candidate_index": 0, "plan_note": "mine"}') is None


def test_hybrid_v3_qwen4_workspace_tools_propagate_to_clef2_system1(tmp_path: Path) -> None:
    ws = AIWorkspace(tmp_path / "ws")
    mem = AIWorkspaceMemory(ws, window_size=4)
    st0 = _sample_state(tick=10, x=0.0, y=0.0, entities=[], resources=[])
    mem.reset(st0, goal="Build remote furnace at (45, -20) and walk back to it")

    cfg = Clef2PolicyConfig(
        model="Qwen/Qwen4-35B-A3B",
        systemone_model="Cloudflare/clef-2",
        use_systemone=True,
        systemone_mode="hybrid",
        confidence_threshold=0.65,
        candidate_constrained=True,
        enable_workspace_tools=True,
        max_tool_turns=3,
        use_ai_coords=True,
        presence_penalty=1.5,
        reasoning_close_mode="soft",
        reserve_answer_tokens=True,
        answer_reserve_tokens=256,
        post_thinking={"presence_penalty": 0.0},
    )
    policy = Clef2SystemOnePolicy(cfg)

    s1_payloads: list[dict[str, Any]] = []
    chat_payloads: list[dict[str, Any]] = []
    step_call = {"s1": 0, "chat": 0}

    def fake_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if path == cfg.systemone_path:
            s1_payloads.append(payload)
            step_call["s1"] += 1
            cands = list(payload["questions"]["next_action"]["criteria"].keys())
            if step_call["s1"] == 1:
                # Step 0: low confidence -> escalate to Qwen4 S2 (override confidence below threshold)
                resp_s1 = make_systemone_response(
                    payload,
                    next_action_probs={cands[0]: 1.0},
                    phase_choice="gather_raw",
                    stuck_prob=0.10,
                    progress_level=0,
                )
                resp_s1["answers"]["next_action"]["confidence"] = 0.35
                resp_s1["answers"]["next_action"]["probabilities"] = {cands[0]: 0.35}
                return resp_s1
            # Step 1: high confidence -> Clef-2 S1 accepts walk_to AI coord with 0 output tokens!
            walk_key = next(
                k for k, desc in payload["questions"]["next_action"]["criteria"].items()
                if "AI coord 'remote_smelter'" in desc
            )
            return make_systemone_response(
                payload,
                next_action_probs={walk_key: 0.92, **{k: 0.08 / max(1, len(cands) - 1) for k in cands if k != walk_key}},
                phase_choice="bootstrap_smelt",
                stuck_prob=0.05,
                progress_level=1,
            )

        # Qwen4 System 2 multi-turn tool calls on Step 0:
        chat_payloads.append(json.loads(json.dumps(payload)))
        step_call["chat"] += 1
        if step_call["chat"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "reasoning_content": "Let me calculate smelting ticks in Python first.",
                            "content": json.dumps(
                                {
                                    "tool": "run_python",
                                    "args": {
                                        "code": (
                                            "import factorio_recipes as fr\n"
                                            "print(fr.smelting_plan('iron-plate', 5)['wall_ticks'])"
                                        )
                                    },
                                }
                            ),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 25},
            }
        if step_call["chat"] == 2:
            return {
                "choices": [
                    {
                        "message": {
                            "reasoning_content": "Now record smelter coords and plan for Clef-2.",
                            "content": json.dumps(
                                {
                                    "tool": "set_coord",
                                    "args": {
                                        "label": "remote_smelter",
                                        "x": 45.0,
                                        "y": -20.0,
                                        "kind": "furnace",
                                        "note": "smelt 5 iron-plate",
                                    },
                                }
                            ),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 150, "completion_tokens": 20},
            }
        if step_call["chat"] == 3:
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "tool": "write_note",
                                    "args": {
                                        "content": "Next: walk to remote_smelter at (45, -20) to collect plates.",
                                        "mode": "append",
                                    },
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 180, "completion_tokens": 18},
            }
        return {
            "choices": [
                {
                    "message": {
                        "content": '{"candidate_index": 0, "plan_note": "Wait then walk to remote_smelter"}'
                    }
                }
            ],
            "usage": {"prompt_tokens": 210, "completion_tokens": 12},
        }

    policy._post_json = fake_post  # type: ignore[method-assign]

    # Step 0: S1 escalates -> Qwen4 runs Python + set_coord + write_note + selects action
    act0 = policy.select_action(st0, 0, [], memory=mem)
    assert act0 == {"cmd": "wait_ticks", "ticks": 60}
    assert policy.workspace_tool_calls == 3
    assert policy.python_runs_count == 1
    assert len(policy.last_python_runs) == 1
    assert "960" in policy.last_python_runs[0]["stdout"]
    assert policy.last_decision_meta is not None
    assert policy.last_decision_meta["decision_source"] == "system2_fallback"
    assert policy.last_decision_meta["workspace_tool_turns"] == 3

    # Verify soft_close / presence_penalty fields and absence of reasoning_budget_tokens
    first_chat = chat_payloads[0]
    assert first_chat["presence_penalty"] == 1.5
    assert first_chat["reasoning_close_mode"] == "soft"
    assert first_chat["reserve_answer_tokens"] is True
    assert first_chat["answer_reserve_tokens"] == 256
    assert first_chat["post_thinking"] == {"presence_penalty": 0.0}
    assert "reasoning_budget_tokens" not in first_chat
    assert "reasoning_soft_close_tokens" not in first_chat

    # Step 1: Clef-2 System 1 receives Qwen4's notes & coords AND walks to AI coord with 0 output tokens!
    act1 = policy.select_action(st0, 1, [], memory=mem)
    assert act1 is not None and act1["cmd"] == "walk_to"
    assert act1["x"] == 45.0 and act1["y"] == -20.0
    assert policy.last_decision_meta is not None
    assert policy.last_decision_meta["decision_source"] == "system1"

    s1_mem_step1 = s1_payloads[1]["state"]["b_dynamic"]["memory"]
    assert "walk to remote_smelter" in s1_mem_step1["ai_notes"]
    assert "remote_smelter" in s1_mem_step1["ai_coords"]


# ---------------------------------------------------------------------------
# 3. Soft-Close & Presence-Penalty Payload Validation
# ---------------------------------------------------------------------------


def test_policy_config_soft_close_and_presence_penalty_validation() -> None:
    cfg = Clef2PolicyConfig(
        presence_penalty=1.5,
        reasoning_close_mode="soft",
        reserve_answer_tokens=True,
        answer_reserve_tokens=512,
        enable_thinking=True,
        post_thinking={"presence_penalty": 0.0, "temperature": 0.2},
    )
    pol = OpenAIChatPolicy(cfg)
    payload = pol._build_chat_payload([{"role": "user", "content": "hi"}])
    assert payload["presence_penalty"] == 1.5
    assert payload["reasoning_close_mode"] == "soft"
    assert payload["reserve_answer_tokens"] is True
    assert payload["answer_reserve_tokens"] == 512
    assert payload["post_thinking"] == {"presence_penalty": 0.0, "temperature": 0.2}
    assert "reasoning_budget_tokens" not in payload

    # When enable_thinking=False, post_thinking is omitted so shelf won't reject it
    cfg_no_think = Clef2PolicyConfig(
        enable_thinking=False,
        presence_penalty=0.5,
        post_thinking={"presence_penalty": 0.0},
    )
    payload_nt = OpenAIChatPolicy(cfg_no_think)._build_chat_payload([{"role": "user", "content": "hi"}])
    assert "post_thinking" not in payload_nt
    assert payload_nt["presence_penalty"] == 0.5

    with pytest.raises(ValueError, match="presence_penalty"):
        Clef2PolicyConfig(presence_penalty=2.5)
    with pytest.raises(ValueError, match="reasoning_close_mode"):
        Clef2PolicyConfig(reasoning_close_mode="auto")
    with pytest.raises(ValueError, match="Unsupported post_thinking"):
        Clef2PolicyConfig(post_thinking={"reasoning_budget_tokens": 100})
    with pytest.raises(ValueError, match="answer_reserve_tokens"):
        Clef2PolicyConfig(answer_reserve_tokens=-1)

    # AB harness factory integration for ai_workspace
    mem = build_memory("ai_workspace")
    assert isinstance(mem, AIWorkspaceMemory)
    task = build_task_spec("freeplay_smelt")
    variant = ABVariantSpec(
        label="hybrid_v3",
        policy_type="clef2_hybrid",
        memory_type="ai_workspace",
        presence_penalty=1.5,
        reasoning_close_mode="soft",
        reserve_answer_tokens=True,
        answer_reserve_tokens=256,
    )
    built_pol = build_policy(variant, task, formatter=pol.formatter)
    assert isinstance(built_pol, Clef2SystemOnePolicy)
    assert built_pol.config.use_ai_coords is True
    assert built_pol.config.enable_workspace_tools is True
    assert built_pol.config.presence_penalty == 1.5
    assert built_pol.config.reasoning_close_mode == "soft"


# ---------------------------------------------------------------------------
# 4. Logit-Bias Utility (`shelf --logit-bias-file`)
# ---------------------------------------------------------------------------


def test_clef2_fim_logit_bias_generation_and_validation(tmp_path: Path) -> None:
    model_dir = _resolve_clef2_model_dir(tmp_path)

    vocab_size = read_vocab_size(model_dir)
    assert vocab_size == 248320

    tokens = detect_fim_special_tokens(model_dir)
    by_content = {t.content: t.token_id for t in tokens}
    assert by_content["<|fim_prefix|>"] == 248060
    assert by_content["<|fim_middle|>"] == 248061
    assert by_content["<|fim_suffix|>"] == 248062
    assert by_content["<|fim_pad|>"] == 248063

    # Text format
    txt_out, written_tokens = generate_clef2_fim_logit_bias_file(
        model_dir, tmp_path / "clef2_fim_bias.txt", fmt="text"
    )
    assert len(written_tokens) >= 4
    parsed_txt = validate_logit_bias_file(txt_out, vocab_size=vocab_size)
    assert (248060, float("-inf")) in parsed_txt
    assert (248061, float("-inf")) in parsed_txt
    assert (248062, float("-inf")) in parsed_txt
    assert (248063, float("-inf")) in parsed_txt

    # JSON format (verify no trailing bytes after `}`)
    json_out, _ = generate_clef2_fim_logit_bias_file(
        model_dir, tmp_path / "clef2_fim_bias.json", fmt="json"
    )
    raw_json = json_out.read_text(encoding="utf-8")
    assert raw_json.startswith("{") and raw_json.endswith("}")
    parsed_json = validate_logit_bias_file(json_out, vocab_size=vocab_size)
    assert parsed_json == parsed_txt


def test_logit_bias_validator_matches_shelf_cpp_edge_cases(tmp_path: Path) -> None:
    # Duplicate last-wins, zero-drop, hard-ban threshold <= -100.0
    p = tmp_path / "valid.txt"
    p.write_text(
        "\ufeff# header\n42 : -12.5 # inline\n7:-100.0\n8 -150.0\n9:-99.5\n10 3.0\n10:-2.0\n99:-5.0\n99:0.0\n",
        encoding="utf-8",
    )
    entries = validate_logit_bias_file(p, vocab_size=12346)
    assert [tid for tid, _ in entries] == [7, 8, 9, 10, 42]
    assert math.isinf(entries[0][1]) and entries[0][1] < 0
    assert math.isinf(entries[1][1]) and entries[1][1] < 0
    assert abs(entries[2][1] - (-99.5)) < 1e-6
    assert abs(entries[3][1] - (-2.0)) < 1e-6
    assert abs(entries[4][1] - (-12.5)) < 1e-6

    # Reject invalid files matching shelf/tests/unit/test_ja_langmix_vocab.cpp
    bad_inputs = [
        "12346:0\n",
        '{"12346": 0}',
        '{"4": []}',
        '{"4": {"5": 0}}',
        '{"4": true}',
        "10 nan\n",
        "10 -inf\n",
        "10 1e40\n",
        "-1 -5.0\n",
        "abc -5.0\n",
        "10\n",
        "10 -1.0 extra\n",
        "[1, 2, 3]",
    ]
    for i, bad in enumerate(bad_inputs):
        bp = tmp_path / f"bad_{i}.txt"
        bp.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            validate_logit_bias_file(bp, vocab_size=12346)

    # Embedded NUL rejected
    nul_path = tmp_path / "nul.txt"
    nul_path.write_bytes(b"1:-5.0\x00bad")
    with pytest.raises(ValueError, match="NUL"):
        validate_logit_bias_file(nul_path, vocab_size=100)


# ---------------------------------------------------------------------------
# 5. Headless 2D Replay Renderer (HTML5 Canvas + H.264 MP4) + AgentRunner snapshot
# ---------------------------------------------------------------------------


def test_agent_runner_snapshot_and_replay_html_mp4(tmp_path: Path) -> None:
    class FakeEnv:
        def __init__(self) -> None:
            self._tick = 10
            self._x = 0.0
            self._y = 0.0
            self.config = None

        def reset(self) -> dict[str, Any]:
            return _sample_state(tick=self._tick, x=self._x, y=self._y)

        def get_state(self) -> dict[str, Any]:
            return _sample_state(tick=self._tick, x=self._x, y=self._y)

        def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
            self._tick += 60
            self._x += 5.0
            self._y += 2.0
            nxt = _sample_state(tick=self._tick, x=self._x, y=self._y, inv={"iron-ore": 5})
            return nxt, {
                "action": action,
                "action_response": {"ok": True, "accepted": True},
                "action_result": {"ok": True, "status": "completed"},
                "wall_seconds": 0.05,
                "wall_timeout": False,
            }

        def close(self) -> None:
            pass

    ws = AIWorkspace(tmp_path / "ws")
    mem = AIWorkspaceMemory(ws)
    cfg = Clef2PolicyConfig(enable_workspace_tools=True, max_tool_turns=2)
    pol = OpenAIChatPolicy(cfg)
    calls = {"n": 0}

    def fake_chat(_path: str, _payload: dict[str, Any]) -> dict[str, Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "reasoning_content": "Check ore math before moving </script> safe test",
                            "content": '{"tool": "run_python", "args": {"code": "print(3*5)"}}',
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            }
        if calls["n"] == 2:
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"tool": "set_coord", "args": {"label": "iron_base", "x": 8.5, "y": 2.5, "kind": "ore"}}'
                        }
                    }
                ],
                "usage": {"prompt_tokens": 60, "completion_tokens": 10},
            }
        return {
            "choices": [{"message": {"content": '{"cmd": "wait_ticks", "ticks": 60}'}}],
            "usage": {"prompt_tokens": 70, "completion_tokens": 8},
        }

    pol._post_json = fake_chat  # type: ignore[method-assign]
    runner = AgentRunner(FakeEnv(), pol, memory=mem, goal="Test snapshot", max_steps=2)  # type: ignore[arg-type]
    traj = runner.run(reset=True)

    assert len(traj["steps"]) == 2
    snap0 = traj["steps"][0]["snapshot"]
    assert snap0["ai_coords"]["iron_base"]["x"] == 8.5
    assert len(snap0["python_runs"]) == 1
    assert "15" in snap0["python_runs"][0]["stdout"]
    assert "safe test" in snap0["reasoning_content"]

    # Render HTML & verify self-contained + script-tag escaping
    html_out = render_replay_html(traj, tmp_path / "replay.html")
    html_text = html_out.read_text(encoding="utf-8")
    assert html_out.is_file() and len(html_text) > 5000
    assert "http://" not in html_text and "https://" not in html_text
    assert "<\\/script>" in html_text  # safely escaped inside embedded JSON
    assert "iron_base" in html_text

    # Render MP4 & verify with ffprobe (when H.264 ffmpeg/ffprobe are available)
    try:
        find_ffmpeg_binary()
        find_ffprobe_binary()
    except RuntimeError:
        pytest.skip("H.264 ffmpeg/ffprobe not available on this host; HTML replay already verified")

    mp4_out = render_replay_mp4(
        traj, tmp_path / "replay.mp4", width=640, height=360, fps=5, hold_frames=2, interp_frames=1
    )
    assert mp4_out.is_file() and mp4_out.stat().st_size > 1000
    info = probe_mp4(mp4_out)
    vstreams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    assert len(vstreams) == 1
    assert vstreams[0]["codec_name"] == "h264"
    assert vstreams[0]["pix_fmt"] == "yuv420p"
    assert int(vstreams[0]["width"]) == 640
    assert int(vstreams[0]["height"]) == 360


def test_replay_renderer_backward_compatible_with_legacy_trajectory(tmp_path: Path) -> None:
    legacy_env = os.environ.get("FACTORIO_LEGACY_TRAJ")
    if legacy_env and Path(legacy_env).expanduser().is_file():
        traj = json.loads(Path(legacy_env).expanduser().read_text(encoding="utf-8"))
    else:
        traj = _build_legacy_trajectory()
    bundle = normalize_trajectory_for_replay(traj)
    assert len(bundle["frames"]) == len(traj["steps"]) + 1
    # Final frame should have both stone-furnace and burner-mining-drill reconstructed
    final_names = {e["name"] for e in bundle["frames"][-1]["entities"]}
    assert "stone-furnace" in final_names
    assert "burner-mining-drill" in final_names
    html_out = render_replay_html(traj, tmp_path / "legacy.html")
    assert html_out.is_file() and html_out.stat().st_size > 10000
