"""Unit tests for RCON client (including multi-packet), state normalization, and Clef-2 policy."""

from __future__ import annotations

import http.server
import json
import socket
import struct
import threading
from typing import Any

import pytest

from factorio_clef2 import (
    Clef2OpenAIPolicy,
    Clef2PolicyConfig,
    CompactJsonFormatter,
    DefaultActionInterface,
    DiffAndGridFormatter,
    FactorioRconClient,
    OpenAIChatPolicy,
    RconError,
    SlidingWindowMemory,
    SummaryScratchpadMemory,
    compact_state_for_prompt,
    extract_json_action,
    normalize_state,
)
from factorio_clef2.rcon_client import (
    SERVERDATA_AUTH,
    SERVERDATA_AUTH_RESPONSE,
    SERVERDATA_EXECCOMMAND,
    SERVERDATA_RESPONSE_VALUE,
)


def _pack_rcon(pkt_id: int, pkt_type: int, body: str) -> bytes:
    payload = body.encode("utf-8") + b"\x00\x00"
    return struct.pack("<iii", 4 + 4 + len(payload), pkt_id, pkt_type) + payload


def _read_rcon(conn: socket.socket) -> tuple[int, int, str]:
    raw_len = b""
    while len(raw_len) < 4:
        chunk = conn.recv(4 - len(raw_len))
        if not chunk:
            raise EOFError
        raw_len += chunk
    (size,) = struct.unpack("<i", raw_len)
    data = b""
    while len(data) < size:
        chunk = conn.recv(size - len(data))
        if not chunk:
            raise EOFError
        data += chunk
    pkt_id, pkt_type = struct.unpack("<ii", data[:8])
    return pkt_id, pkt_type, data[8:-2].decode("utf-8")


class _MockRconServer:
    def __init__(self, password: str, handler) -> None:
        self.password = password
        self.handler = handler
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.sock.listen(4)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self.sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)

    def _serve(self) -> None:
        self.sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(2.0)
                try:
                    while not self._stop.is_set():
                        pkt_id, pkt_type, body = _read_rcon(conn)
                        if pkt_type == SERVERDATA_AUTH:
                            # Mimic Factorio: send dummy RESPONSE_VALUE then AUTH_RESPONSE
                            conn.sendall(_pack_rcon(pkt_id, SERVERDATA_RESPONSE_VALUE, ""))
                            if body == self.password:
                                conn.sendall(_pack_rcon(pkt_id, SERVERDATA_AUTH_RESPONSE, ""))
                            else:
                                conn.sendall(_pack_rcon(-1, SERVERDATA_AUTH_RESPONSE, ""))
                                break
                        elif pkt_type == SERVERDATA_EXECCOMMAND:
                            chunks = self.handler(body)
                            for c in chunks:
                                conn.sendall(_pack_rcon(pkt_id, SERVERDATA_RESPONSE_VALUE, c))
                except (EOFError, OSError):
                    pass


def test_rcon_auth_and_multipacket_large_json() -> None:
    large_payload = {
        "ok": True,
        "tick": 42,
        "items": [{"id": i, "label": f"entity_{i:04d}_" + ("x" * 30)} for i in range(250)],
    }
    raw_json = json.dumps(large_payload, separators=(",", ":"))
    assert len(raw_json) > 10_000

    def handler(cmd: str) -> list[str]:
        assert cmd.startswith("/clef2 ")
        # Split into 3500-byte packets to exercise multi-packet reassembly
        return [raw_json[i : i + 3500] for i in range(0, len(raw_json), 3500)]

    srv = _MockRconServer("secret123", handler)
    srv.start()
    try:
        with FactorioRconClient("127.0.0.1", srv.port, "secret123", timeout=3.0) as client:
            resp = client.clef2({"cmd": "get_state"})
            assert resp["ok"] is True
            assert resp["tick"] == 42
            assert len(resp["items"]) == 250
            assert resp["items"][249]["id"] == 249

        with pytest.raises(RconError, match="authentication failed"):
            with FactorioRconClient("127.0.0.1", srv.port, "wrongpass", timeout=3.0):
                pass
    finally:
        srv.stop()


def test_normalize_state_lua_empty_tables() -> None:
    raw = {
        "ok": True,
        "tick": 10,
        "scenario_info": {"level_name": "supply", "delivery_chests": {}},
        "agent": {"initialized": True, "crafting_queue": {}, "inventory": {}},
        "nearby_resources": {},
        "nearby_entities": {},
        "available_recipes": {},
    }
    norm = normalize_state(raw)
    assert norm["nearby_resources"] == []
    assert norm["nearby_entities"] == []
    assert norm["available_recipes"] == []
    assert norm["agent"]["crafting_queue"] == []
    assert norm["scenario_info"]["delivery_chests"] == []


def test_extract_json_action_variants() -> None:
    a1 = extract_json_action(
        '<think>Let me mine stone first.</think>\n```json\n{"cmd":"mine_nearest","resource_name":"stone","count":5}\n```'
    )
    assert a1 == {"cmd": "mine_nearest", "resource_name": "stone", "count": 5}

    a2 = extract_json_action('Here is the action: {"action":"wait_ticks","ticks":60}')
    assert a2 == {"cmd": "wait_ticks", "ticks": 60}

    with pytest.raises(ValueError, match="Disallowed"):
        extract_json_action('{"cmd":"cheat_spawn_rocket"}')


def test_clef2_openai_policy_chat_and_systemone() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            calls.append((self.path, body))
            if self.path == "/v1/systemone":
                resp = {"urgency": "low", "recommended_subgoal": "mine_stone"}
            elif self.path == "/v1/chat/completions":
                resp = {
                    "choices": [
                        {
                            "message": {
                                "content": '{"cmd":"mine_nearest","resource_name":"stone","count":5}'
                            }
                        }
                    ]
                }
            else:
                self.send_response(404)
                self.end_headers()
                return
            out = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        policy = Clef2OpenAIPolicy(
            Clef2PolicyConfig(
                base_url=f"http://127.0.0.1:{port}",
                model="clef-2-test",
                use_systemone=True,
                goal="Craft a stone furnace",
            )
        )
        dummy_state = {
            "tick": 1,
            "surface": "nauvis",
            "scenario_info": {"level_name": "freeplay", "game_finished": False},
            "agent": {"position": {"x": 0, "y": 0}, "health": 250, "inventory": {}},
            "nearby_resources": [],
            "nearby_entities": [],
            "production_stats": {"produced": {}, "consumed": {}},
            "research": {"current": None, "progress": 0},
        }
        digest = compact_state_for_prompt(dummy_state)
        assert digest["tick"] == 1
        act = policy.select_action(dummy_state, 0, [])
        assert act == {"cmd": "mine_nearest", "resource_name": "stone", "count": 5}
        assert [c[0] for c in calls] == ["/v1/systemone", "/v1/chat/completions"]
        assert policy.last_systemone_response == {
            "urgency": "low",
            "recommended_subgoal": "mine_stone",
        }
    finally:
        server.shutdown()
        server.server_close()


def test_three_layer_formatter_memory_and_action_interface() -> None:
    s0 = {
        "tick": 1,
        "surface": "nauvis",
        "scenario_info": {"level_name": "freeplay", "game_finished": False},
        "agent": {"position": {"x": 0.0, "y": 0.0}, "health": 250, "inventory": {}},
        "nearby_resources": [
            {"name": "iron-ore", "nearest": {"x": 8.0, "y": 0.0}, "distance": 8.0, "total_amount": 5000, "tile_count": 40},
            {"name": "stone", "nearest": {"x": -4.0, "y": 4.0}, "distance": 5.7, "total_amount": 2000, "tile_count": 20},
        ],
        "nearby_entities": [
            {"unit_number": 9, "name": "stone-furnace", "position": {"x": 4.0, "y": -4.0}, "status": "working"}
        ],
        "production_stats": {"produced": {}, "consumed": {}},
        "research": {"current": None, "progress": 0},
    }
    s1 = {
        **s0,
        "tick": 50,
        "agent": {"position": {"x": 0.0, "y": 0.0}, "health": 250, "inventory": {"stone": 5}},
        "production_stats": {"produced": {"stone": 5}, "consumed": {}},
    }

    mem = SummaryScratchpadMemory(window_size=4)
    mem.reset(s0, goal="Smelt iron-plate")
    mem.record_step(
        {
            "step": 0,
            "tick_before": 1,
            "tick_after": 50,
            "tick_delta": 49,
            "action": {"cmd": "mine_nearest", "resource_name": "stone", "count": 5},
            "action_result": {"ok": True},
        },
        s1,
    )
    mem_view = mem.render_for_prompt()
    assert mem_view["last_diff"]["inventory_delta"] == {"stone": 5}
    assert any("first produced stone" in m for m in mem_view["milestones"])

    # Swappable formatters produce valid distinct prompt representations
    json_fmt = CompactJsonFormatter()
    grid_fmt = DiffAndGridFormatter(grid_radius=16, cell_size=4)
    txt_json = json_fmt.format_prompt_text(s1, mem, goal="Smelt iron-plate", step_idx=1)
    txt_grid = grid_fmt.format_prompt_text(s1, mem, goal="Smelt iron-plate", step_idx=1)
    assert json.loads(txt_json)["step"] == 1
    assert "LOCAL MAP" in txt_grid and "@" in txt_grid and "I" in txt_grid and "F" in txt_grid

    # ActionInterface extracts both action and plan_note cleanly
    iface = DefaultActionInterface()
    action, note = iface.parse_response(
        '{"cmd":"craft","recipe":"stone-furnace","count":1,"plan_note":"craft furnace next"}'
    )
    assert action == {"cmd": "craft", "recipe": "stone-furnace", "count": 1}
    assert note == "craft furnace next"
    mem.add_plan_note(note)
    assert mem.get_plan_notes() == ["craft furnace next"]

    # Confirm SlidingWindowMemory and OpenAIChatPolicy instantiate cleanly with custom layers
    sw_mem = SlidingWindowMemory(window_size=3)
    sw_mem.reset(s0, goal="Test")
    chat_pol = OpenAIChatPolicy(
        Clef2PolicyConfig(model="qwen4-35b-a3b"),
        formatter=grid_fmt,
        action_interface=iface,
    )
    assert chat_pol.name == "openai_chat:qwen4-35b-a3b"
    assert chat_pol.formatter.name == grid_fmt.name


def test_rcon_utf8_delayed_fragments_and_text_boundary():
    import time

    client_sock, peer = socket.socketpair()
    client = FactorioRconClient(timeout=1.2)
    client._sock = client_sock

    def reply():
        with peer:
            req, _, _ = _read_rcon(peer)
            raw = '{"city":"京都","nested":{"x":1}}'.encode()
            for index, part in enumerate((raw[:10], raw[10:-1], raw[-1:])):
                if index == 1:
                    time.sleep(0.30)
                packet = struct.pack("<iii", len(part) + 10, req, 0) + part + b"\0\0"
                peer.sendall(packet[:3])
                peer.sendall(packet[3:])
            req, _, _ = _read_rcon(peer)
            marker, _, command = _read_rcon(peer)
            assert command == "/version"
            peer.sendall(_pack_rcon(req - 1, 0, "stale"))
            peer.sendall(_pack_rcon(req, 0, "abc"))
            time.sleep(0.06)
            peer.sendall(_pack_rcon(req, 0, "def") + _pack_rcon(marker, 0, "2.1.25"))

    thread = threading.Thread(target=reply, daemon=True)
    thread.start()
    try:
        assert client.command_json("json") == {"city": "京都", "nested": {"x": 1}}
        assert client.command("text") == "abcdef"
    finally:
        client.close()
        thread.join(2)


@pytest.mark.parametrize("bad_packet", [struct.pack("<i", 9), struct.pack("<i", 2**25),
                                        _pack_rcon(1, 0, "ok")[:-2] + b"xx"])
def test_rcon_bad_framing_closes_without_replay(bad_packet):
    sock, peer = socket.socketpair()
    with peer:
        client = FactorioRconClient()
        client._sock = sock
        peer.sendall(bad_packet)
        with pytest.raises(RconError, match="Invalid RCON packet"):
            client.command_json("request")
        assert not client.connected
        assert _read_rcon(peer)[2] == "request"


def test_rcon_partial_frame_timeout_does_not_replay():
    import time

    calls = []

    def handler(cmd):
        calls.append(cmd)
        time.sleep(0.2)
        return ['{"ok":true}']

    srv = _MockRconServer("pw", handler)
    srv.start()
    try:
        with FactorioRconClient(port=srv.port, password="pw", timeout=0.08) as client:
            with pytest.raises(RconError, match="Timed out"):
                client.clef2({"cmd": "wait_ticks", "ticks": 1})
            assert not client.connected
    finally:
        srv.stop()
    assert len(calls) == 1


@pytest.mark.parametrize("raw", [
    '<think>{"cmd":"stop_action"}', '{"cmd":"stop_action"} {"cmd":"stop_action"}',
    '{"cmd":[]}', '{"cmd":"wait_ticks","ticks":NaN}', '{"cmd":"walk_to","x":1e999,"y":1}',
    '{"cmd":"walk_to","x":0}', '{"cmd":"wait_ticks","ticks":false}',
    '{"cmd":"stop_action","action":"init_agent"}', '[{"cmd":"stop_action"}]',
])
def test_policy_rejects_ambiguous_or_invalid_actions(raw):
    with pytest.raises(ValueError):
        DefaultActionInterface().parse_response(raw)


def test_memory_limits_and_formatters():
    with pytest.raises(ValueError):
        SlidingWindowMemory(window_size=-1)
    with pytest.raises(ValueError):
        DiffAndGridFormatter(cell_size=0)
    with pytest.raises(ValueError):
        CompactJsonFormatter(max_entities=-1)
    memory = SlidingWindowMemory(window_size=0, max_plan_notes=0)
    memory.reset({})
    memory.add_plan_note("test")
    memory.record_step({}, {})
    assert memory.get_plan_notes() == memory.get_recent_history() == []
    assert not memory._history
    state = {"scenario_info": {"required": {"stone": 15}, "remaining_ticks": 100},
             "nearby_resources": {}, "nearby_entities": {}}
    for formatter in (DiffAndGridFormatter(grid_radius=0), CompactJsonFormatter()):
        prompt = formatter.format_prompt_text(state, memory, goal="goal", step_idx=0)
        assert "remaining_ticks" in prompt and "stone" in prompt
    mem = SummaryScratchpadMemory(window_size=1, max_plan_notes=1)
    mem.reset({"production_stats": {"produced": {"stone": 1}}})
    for n in range(3):
        mem.add_plan_note(str(n))
        mem.record_step({"step": n, "action": {}}, {"production_stats": {"produced": {"stone": n + 2}}})
    assert len(mem._history) == 1
    assert mem.get_plan_notes() == ["2"]
    assert not mem.render_for_prompt()["milestones"]


def test_policy_recovery_and_fast_path(monkeypatch):
    policy = Clef2OpenAIPolicy(Clef2PolicyConfig(use_systemone=True))
    mem = SlidingWindowMemory()
    mem.reset({}, goal="test")
    replies = iter([
        {"action": {"cmd": "walk_to"}, "plan_note": "invalid"},
        {"choices": [{"message": {"content": "<THINK>unfinished"}}]},
        {"choices": [{"message": {"content": '<THINK>x</THINK>{"cmd":"wait_ticks","ticks":3}'}}]},
        {"action": {"cmd": "stop_action", "plan_note": "done"}},
        [],
        {"choices": [{"message": {"content": '{"cmd":"wait_ticks","ticks":4}'}}]},
    ])
    monkeypatch.setattr(policy, "_post_json", lambda *args: next(replies))
    assert policy.select_action({}, 0, [], memory=mem) == {"cmd": "wait_ticks", "ticks": 3}
    assert policy.select_action({}, 1, [], memory=mem) == {"cmd": "stop_action"}
    assert mem.get_plan_notes() == ["done"]
    assert policy.last_raw_response is None and policy.last_prompt_text is None
    assert policy.select_action({}, 2, [], memory=mem)["ticks"] == 4
    assert (policy.chat_calls, policy.systemone_calls, policy.invalid_outputs) == (3, 3, 3)


def test_runner_invalid_output_and_metric_attribution(monkeypatch):
    from factorio_clef2 import AgentRunner, FactorioEnvConfig, RuleBasedPolicy

    class Env:
        config = FactorioEnvConfig(rcon_password="NEVER_LOG_THIS")

        def reset(self):
            self.n = 0
            return {"tick": 3}

        def step(self, action):
            self.n += 1
            return {"tick": self.n + 3}, {
                "action": action, "action_response": {"ok": self.n != 1, "accepted": self.n != 1},
                "action_result": {"ok": True}, "wall_timeout": self.n == 2, "wall_seconds": 0.1,
            }

    env = Env()
    policy = OpenAIChatPolicy(Clef2PolicyConfig(api_key="DONT_LOG"), formatter=DiffAndGridFormatter())
    monkeypatch.setattr(policy, "_post_json", lambda *args: {"choices": []})
    runner = AgentRunner(env, policy, goal="episode goal")
    for _ in range(2):
        traj = runner.run()
        assert traj["termination_reason"] == "invalid_policy_output"
        assert traj["metrics"]["action_success_rate"] is None
        assert traj["metrics"]["invalid_outputs"] == traj["metrics"]["chat_calls"] == 2
        assert "GOAL: episode goal" in policy.last_prompt_text
        assert "NEVER_LOG_THIS" not in json.dumps(traj) and "DONT_LOG" not in json.dumps(traj)
    traj = AgentRunner(env, RuleBasedPolicy(actions=[{"cmd": "wait_ticks", "ticks": 1}] * 3)).run()
    assert traj["metrics"]["actions_succeeded"] == 1
    assert traj["metrics"]["action_success_rate"] == 0.3333
    assert traj["metrics"]["wall_timeouts"] == 1


def test_run_directory_ownership_and_port_conflicts(tmp_path):
    from factorio_clef2 import FactorioEnv, FactorioEnvConfig

    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "keep"
    marker.write_text("untouched")
    for bad in ("..", "../escape", str(tmp_path / "absolute"), "existing"):
        env = FactorioEnv(FactorioEnvConfig(work_root=tmp_path, run_id=bad))
        with pytest.raises((ValueError, FileExistsError)):
            env.reset()
        assert env.run_dir is None
    assert marker.read_text() == "untouched"
    for kind, arg in [(socket.SOCK_STREAM, "rcon_port"), (socket.SOCK_DGRAM, "udp_port")]:
        with socket.socket(socket.AF_INET, kind) as sock:
            sock.bind(("127.0.0.1", 0))
            cfg = FactorioEnvConfig(mode="scenario", scenario="base/freeplay", work_root=tmp_path,
                                    **{arg: sock.getsockname()[1]})
            env = FactorioEnv(cfg)
            with pytest.raises(OSError):
                env.reset()
            assert env._proc is env.run_dir is None
    env = FactorioEnv(FactorioEnvConfig(work_root=tmp_path, mod_src=tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        env.reset()
    assert list(tmp_path.iterdir()) == [existing]


def test_runner_closes_owned_environment_after_policy_failure():
    from factorio_clef2 import AgentRunner, RuleBasedPolicy

    class Env:
        closed = False

        def reset(self):
            return {}

        def close(self):
            self.closed = True

    def fail(*args):
        raise RuntimeError("policy failure")

    env = Env()
    with pytest.raises(RuntimeError, match="policy failure"):
        AgentRunner(env, RuleBasedPolicy(fn=fail)).run()
    assert env.closed


def test_rcon_absolute_timeout_during_partial_frame():
    import time

    sock, peer = socket.socketpair()
    client = FactorioRconClient(timeout=0.12)
    client._sock = sock

    def drip():
        with peer:
            req, _, _ = _read_rcon(peer)
            try:
                for byte in _pack_rcon(req, 0, '{"ok":true}'):
                    peer.sendall(bytes([byte]))
                    time.sleep(0.03)
            except OSError:
                return

    thread = threading.Thread(target=drip, daemon=True)
    thread.start()
    start = time.monotonic()
    try:
        with pytest.raises(RconError, match="Timed out"):
            client.command_json("json")
        assert time.monotonic() - start < 0.5
        assert not client.connected
    finally:
        client.close()
        thread.join(2)
