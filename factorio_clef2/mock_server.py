"""Local HTTP mock server implementing official Cloudflare/clef-2 `/v1/systemone` & `/v1/chat/completions`.

Intended strictly for CPU-only unit tests, real Factorio 2.1.25 E2E verification, and
offline A/B harness smoke runs without GPU dependencies.
"""

from __future__ import annotations

import http.server
import json
import re
import threading
from typing import Any, Callable, Mapping

from .runner import validate_systemone_request

SystemOneHandler = Callable[[dict[str, Any]], dict[str, Any]]
ChatHandler = Callable[[dict[str, Any]], dict[str, Any]]


def _estimate_tokens(obj: Any) -> int:
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return max(16, (len(raw) + 3) // 4)


def make_systemone_response(
    request: Mapping[str, Any],
    *,
    next_action_probs: Mapping[str, float],
    phase_choice: str = "gather_raw",
    phase_confidence: float = 0.88,
    stuck_prob: float = 0.05,
    need_system2_prob: float | None = None,
    progress_level: int = 0,
    progress_confidence: float = 0.80,
) -> dict[str, Any]:
    """Build a strictly conforming official Cloudflare/clef-2 `/v1/systemone` response."""
    validate_systemone_request(request)
    questions = request["questions"]
    answers: dict[str, Any] = {}

    # next_action (`choice`)
    if "next_action" in questions:
        na_criteria = questions["next_action"]["criteria"]
        opts = [str(k) for k in na_criteria.keys()]
        weights = {k: max(0.0, float(next_action_probs.get(k, 0.0))) for k in opts}
        total = sum(weights.values())
        if total <= 0.0:
            probs = {k: 1.0 / len(opts) for k in opts}
        else:
            probs = {k: weights[k] / total for k in opts}
        best = max(opts, key=probs.__getitem__)
        answers["next_action"] = {
            "type": "choice",
            "choice": best,
            "confidence": round(probs[best], 4),
            "probabilities": {k: round(probs[k], 4) for k in opts},
        }

    # phase (`choice`)
    if "phase" in questions:
        ph_criteria = questions["phase"]["criteria"]
        opts = [str(k) for k in ph_criteria.keys()]
        chosen = phase_choice if phase_choice in opts else opts[0]
        rem = max(0.0, 1.0 - phase_confidence)
        other_p = rem / max(1, len(opts) - 1) if len(opts) > 1 else 0.0
        probs = {k: (phase_confidence if k == chosen else other_p) for k in opts}
        answers["phase"] = {
            "type": "choice",
            "choice": chosen,
            "confidence": round(probs[chosen], 4),
            "probabilities": {k: round(probs[k], 4) for k in opts},
        }

    # stuck_or_looping (`noul`)
    if "stuck_or_looping" in questions:
        answers["stuck_or_looping"] = {
            "type": "noul",
            "noul": round(min(1.0, max(0.0, float(stuck_prob))), 4),
        }

    # need_system2 (`noul`, optional question)
    if "need_system2" in questions:
        eff_need_s2 = 0.10 if need_system2_prob is None else float(need_system2_prob)
        answers["need_system2"] = {
            "type": "noul",
            "noul": round(min(1.0, max(0.0, eff_need_s2)), 4),
        }

    # plan_progress (`score`)
    if "plan_progress" in questions:
        sc_criteria = list(questions["plan_progress"]["criteria"])
        n = len(sc_criteria)
        lvl = max(0, min(n - 1, int(progress_level)))
        rem = max(0.0, 1.0 - progress_confidence)
        other_p = rem / max(1, n - 1) if n > 1 else 0.0
        levels = [str(i) for i in range(n)]
        probs = {str(i): (progress_confidence if i == lvl else other_p) for i in range(n)}
        score = sum(i * probs[str(i)] for i in range(n))
        answers["plan_progress"] = {
            "type": "score",
            "score": round(score, 4),
            "confidence": round(max(probs.values()), 4),
            "legend": dict(zip(levels, sc_criteria)),
            "probabilities": {k: round(probs[k], 4) for k in levels},
        }

    return {
        "model": str(request["model"]),
        "answers": answers,
        "usage": {
            "input_tokens": _estimate_tokens(request),
            "output_tokens": 0,
        },
    }


def _find_candidate_key(
    criteria: Mapping[str, str],
    *substrings: str,
) -> str | None:
    for key, desc in criteria.items():
        if all(sub in desc for sub in substrings):
            return key
    return None


def _sharp_probs(criteria: Mapping[str, str], chosen: str, top_conf: float) -> dict[str, float]:
    keys = list(criteria.keys())
    if len(keys) <= 1:
        return {chosen: 1.0}
    rest = max(0.0, 1.0 - top_conf) / (len(keys) - 1)
    return {k: (top_conf if k == chosen else rest) for k in keys}


def heuristic_factorio_systemone_handler(
    request: dict[str, Any],
    *,
    confidence: float = 0.91,
    stuck_prob: float = 0.04,
    need_system2_prob: float | Callable[[dict[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Read ONLY the official `/v1/systemone` request and score candidate choices sensibly."""
    state = request["state"]
    dyn = state.get("b_dynamic") if isinstance(state, Mapping) else {}
    if not isinstance(dyn, Mapping):
        dyn = {}
    criteria: dict[str, str] = dict(request["questions"]["next_action"]["criteria"])
    keys = list(criteria.keys())
    fallback_key = keys[0]

    scenario = dyn.get("scenario") or {}
    agent = dyn.get("agent") or {}
    inv = agent.get("inventory") or {}
    entities = dyn.get("nearby_entities") or []
    prod = (dyn.get("production_stats") or {}).get("produced") or {}

    chosen: str | None = None
    phase = "gather_raw"
    progress = 0

    # --- Branch A: base/supply scenario ---
    if scenario.get("level_name") == "supply" or scenario.get("source_scenario") == "base/supply":
        required = scenario.get("required") or {}
        delivered = scenario.get("delivered") or {}
        chests = scenario.get("delivery_chests") or []
        any_chest_loaded = any(bool(c.get("contents")) for c in chests if isinstance(c, Mapping))

        if any_chest_loaded:
            chosen = _find_candidate_key(criteria, "wait_ticks")
            phase = "deliver"
            progress = 2
        else:
            for item_name, req_qty in sorted(required.items()):
                need = int(req_qty) - int(delivered.get(item_name, 0))
                if need <= 0:
                    continue
                have = int(inv.get(item_name, 0))
                if have > 0:
                    k_ins = _find_candidate_key(criteria, "insert_item", item_name, "delivery")
                    if k_ins is not None:
                        chosen = k_ins
                        phase = "deliver"
                        progress = 2 if int(delivered.get(item_name, 0)) > 0 else 1
                        break
                    if have >= min(5, need):
                        k_walk = _find_candidate_key(criteria, "walk_to", "delivery chest")
                        if k_walk is not None:
                            chosen = k_walk
                            phase = "deliver"
                            progress = 1
                            break
                k_mine = _find_candidate_key(criteria, "mine_nearest", item_name)
                if k_mine is not None:
                    chosen = k_mine
                    phase = "gather_raw"
                    progress = 1 if int(delivered.get(item_name, 0)) > 0 else 0
                    break
        if chosen is None:
            chosen = _find_candidate_key(criteria, "wait_ticks") or fallback_key
            phase = "deliver"
            progress = 3
    else:
        # --- Branch B: Freeplay smelting / automation ---
        furnaces = [e for e in entities if isinstance(e, Mapping) and e.get("name") == "stone-furnace"]
        if furnaces:
            f = furnaces[0]
            invs = f.get("inventories") or {}
            status = str(f.get("status") or "")
            if (invs.get("output") or {}).get("iron-plate", 0) > 0:
                chosen = _find_candidate_key(criteria, "take_item", "iron-plate")
                phase = "bootstrap_smelt"
                progress = 3
            elif status == "working":
                chosen = _find_candidate_key(criteria, "wait_ticks")
                phase = "bootstrap_smelt"
                progress = 2
            elif not (invs.get("fuel") or {}):
                chosen = (
                    _find_candidate_key(criteria, "insert_item", "coal", "fuel")
                    or _find_candidate_key(criteria, "insert_item", "wood", "fuel")
                    or _find_candidate_key(criteria, "walk_to", "stone-furnace")
                    or _find_candidate_key(criteria, "mine_nearest", "coal")
                )
                phase = "bootstrap_smelt"
                progress = 2
            elif not (invs.get("input") or {}):
                chosen = (
                    _find_candidate_key(criteria, "insert_item", "iron-ore", "input")
                    or _find_candidate_key(criteria, "walk_to", "stone-furnace")
                    or _find_candidate_key(criteria, "mine_nearest", "iron-ore")
                )
                phase = "bootstrap_smelt"
                progress = 2
            else:
                chosen = _find_candidate_key(criteria, "wait_ticks")
                phase = "bootstrap_smelt"
                progress = 2
        else:
            if inv.get("stone-furnace", 0) >= 1 and inv.get("iron-ore", 0) >= 3 and inv.get("coal", 0) >= 2:
                chosen = _find_candidate_key(criteria, "place_entity", "stone-furnace")
                phase = "bootstrap_smelt"
                progress = 1
            elif inv.get("stone", 0) < 5 and inv.get("stone-furnace", 0) < 1:
                chosen = _find_candidate_key(criteria, "mine_nearest", "stone")
                phase = "gather_raw"
                progress = 0
            elif inv.get("iron-ore", 0) < 3:
                chosen = _find_candidate_key(criteria, "mine_nearest", "iron-ore")
                phase = "gather_raw"
                progress = 1
            elif inv.get("coal", 0) < 2:
                chosen = _find_candidate_key(criteria, "mine_nearest", "coal")
                phase = "gather_raw"
                progress = 1
            elif inv.get("stone-furnace", 0) < 1:
                chosen = _find_candidate_key(criteria, "craft", "stone-furnace")
                phase = "bootstrap_smelt"
                progress = 1
            else:
                chosen = _find_candidate_key(criteria, "place_entity", "stone-furnace")
                phase = "bootstrap_smelt"
                progress = 1

        if prod.get("iron-plate", 0) > 0:
            progress = 3
        if chosen is None:
            chosen = _find_candidate_key(criteria, "wait_ticks") or fallback_key

    resolved_need_s2: float | None = None
    if "need_system2" in request.get("questions", {}):
        if callable(need_system2_prob):
            resolved_need_s2 = float(need_system2_prob(request))
        elif need_system2_prob is not None:
            resolved_need_s2 = float(need_system2_prob)
        else:
            chosen_desc = str(criteria.get(chosen, ""))
            if any(
                tok in chosen_desc
                for tok in ("place_entity", "set_recipe", "start_research")
            ):
                resolved_need_s2 = 0.72
            else:
                resolved_need_s2 = 0.12

    return make_systemone_response(
        request,
        next_action_probs=_sharp_probs(criteria, chosen, confidence),
        phase_choice=phase,
        stuck_prob=stuck_prob,
        need_system2_prob=resolved_need_s2,
        progress_level=progress,
    )


def heuristic_factorio_chat_handler(request: dict[str, Any]) -> dict[str, Any]:
    """OpenAI-compatible `/v1/chat/completions` mock handler for System 2 fallback & chat baseline."""
    messages = request.get("messages") or []
    user_text = ""
    for m in reversed(messages):
        if isinstance(m, Mapping) and m.get("role") == "user":
            user_text = str(m.get("content") or "")
            break

    action: dict[str, Any] | None = None
    fallback_reason = "fallback"
    top_candidate_key: str | None = None
    # 1. If SYSTEMONE_JUDGMENT was injected by hybrid policy, use top_candidates[0].action!
    marker = "SYSTEMONE_JUDGMENT:"
    if marker in user_text:
        try:
            jraw = user_text.split(marker, 1)[1].split("\nLEGAL CANDIDATE ACTIONS [", 1)[0].strip()
            judgment = json.loads(jraw)
            fallback_reason = str(judgment.get("fallback_reason") or "fallback")
            tops = (judgment.get("next_action") or {}).get("top_candidates") or []
            if tops and isinstance(tops[0].get("action"), dict):
                action = dict(tops[0]["action"])
                action["plan_note"] = f"system2_resolved:{fallback_reason}"
                if isinstance(tops[0].get("key"), str):
                    top_candidate_key = tops[0]["key"]
        except (ValueError, TypeError, KeyError):
            action = None

    # 1b. If Candidate-Constrained mode is active, reply with `{"candidate_index": ..., "plan_note": ...}`.
    cand_marker = "LEGAL CANDIDATE ACTIONS ["
    if cand_marker in user_text:
        cand_block = user_text.split(cand_marker, 1)[1]
        cand_actions: list[tuple[int, dict[str, Any]]] = []
        for line in cand_block.splitlines():
            m_line = re.match(r"^\[(\d+)\]\s+\([^)]+\)\s+.*?\|\s+(\{.*\})\s*$", line.strip())
            if m_line:
                try:
                    cand_actions.append((int(m_line.group(1)), json.loads(m_line.group(2))))
                except ValueError:
                    continue
        chosen_idx = 0
        if cand_actions:
            chosen_idx = cand_actions[0][0]
            if action is not None:
                clean_target = {k: v for k, v in action.items() if k != "plan_note"}
                matched = next(
                    (idx for idx, act in cand_actions if act == clean_target),
                    None,
                )
                if matched is not None:
                    chosen_idx = matched
                elif top_candidate_key and top_candidate_key.startswith("c"):
                    try:
                        k_idx = int(top_candidate_key[1:])
                        if any(idx == k_idx for idx, _ in cand_actions):
                            chosen_idx = k_idx
                    except ValueError:
                        pass
        constrained_resp = {
            "candidate_index": chosen_idx,
            "plan_note": f"system2_resolved:{fallback_reason}",
        }
        content = json.dumps(constrained_resp, separators=(",", ":"), ensure_ascii=False)
        prompt_tokens = _estimate_tokens(messages)
        completion_tokens = max(12, (len(content) + 3) // 4 + 24)
        return {
            "id": "chatcmpl-mock-system2",
            "object": "chat.completion",
            "model": str(request.get("model") or "mock-chat"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    # 2. Otherwise inspect JSON payload from CompactJsonFormatter or plain state text.
    if action is None:
        obs: dict[str, Any] = {}
        try:
            parsed = json.loads(user_text.split("\nSYSTEMONE_JUDGMENT:", 1)[0])
            if isinstance(parsed, dict):
                obs = parsed.get("observation") or {}
        except ValueError:
            # Parse minimal info from DiffAndGridFormatter text if needed.
            m_inv = re.search(r"inv=(\{[^\n]*\})", user_text)
            if m_inv:
                try:
                    obs["agent"] = {"inventory": json.loads(m_inv.group(1).replace("'", '"'))}
                except ValueError:
                    pass

        from .candidates import CandidateActionGenerator

        cand_set = CandidateActionGenerator().generate(obs)
        fake_req = {
            "model": str(request.get("model") or "mock-chat"),
            "state": {
                "a_static": {"game": "Factorio 2.1.25"},
                "b_dynamic": {
                    "scenario": obs.get("scenario") or {},
                    "agent": obs.get("agent") or {},
                    "nearby_entities": obs.get("nearby_entities") or [],
                    "production_stats": obs.get("production_stats") or {},
                },
            },
            "questions": {
                "next_action": {"type": "choice", "criteria": cand_set.criteria},
            },
        }
        s1 = heuristic_factorio_systemone_handler(fake_req)
        best_key = s1["answers"]["next_action"]["choice"]
        action = dict(cand_set.action_map[best_key])

    content = json.dumps(action, separators=(",", ":"), ensure_ascii=False)
    prompt_tokens = _estimate_tokens(messages)
    completion_tokens = max(12, (len(content) + 3) // 4 + 24)
    return {
        "id": "chatcmpl-mock-system2",
        "object": "chat.completion",
        "model": str(request.get("model") or "mock-chat"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


class MockSystemOneServer:
    """Thread-safe local HTTP mock server for `/v1/systemone` and `/v1/chat/completions`."""

    def __init__(
        self,
        *,
        systemone_handler: SystemOneHandler | None = None,
        chat_handler: ChatHandler | None = None,
        validate_requests: bool = True,
        need_system2_prob: float | Callable[[dict[str, Any]], float] | None = None,
    ) -> None:
        self.need_system2_prob = need_system2_prob
        if systemone_handler is not None:
            self.systemone_handler: SystemOneHandler = systemone_handler
        else:
            self.systemone_handler = lambda req: heuristic_factorio_systemone_handler(
                req,
                need_system2_prob=self.need_system2_prob,
            )
        self.chat_handler: ChatHandler = chat_handler or heuristic_factorio_chat_handler
        self.validate_requests = validate_requests
        self._lock = threading.Lock()
        self.call_log: list[tuple[str, dict[str, Any]]] = []
        self.systemone_requests: list[dict[str, Any]] = []
        self.systemone_responses: list[dict[str, Any]] = []
        self.chat_requests: list[dict[str, Any]] = []
        self.chat_responses: list[dict[str, Any]] = []
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._server is None:
            raise RuntimeError("MockSystemOneServer is not started")
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> "MockSystemOneServer":
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                try:
                    body = json.loads(raw)
                except ValueError as exc:
                    self._send_json(400, {"error": f"invalid_json: {exc}"})
                    return

                if self.path == "/v1/systemone":
                    if parent.validate_requests:
                        try:
                            validate_systemone_request(body)
                        except ValueError as exc:
                            self._send_json(400, {"error": f"invalid_systemone_request: {exc}"})
                            return
                    with parent._lock:
                        parent.call_log.append((self.path, body))
                        parent.systemone_requests.append(body)
                    resp = parent.systemone_handler(body)
                    with parent._lock:
                        parent.systemone_responses.append(resp)
                    self._send_json(200, resp)
                elif self.path == "/v1/chat/completions":
                    with parent._lock:
                        parent.call_log.append((self.path, body))
                        parent.chat_requests.append(body)
                    resp = parent.chat_handler(body)
                    with parent._lock:
                        parent.chat_responses.append(resp)
                    self._send_json(200, resp)
                else:
                    self._send_json(404, {"error": f"unknown path: {self.path}"})

            def _send_json(self, status: int, obj: Any) -> None:
                data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def __enter__(self) -> "MockSystemOneServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
