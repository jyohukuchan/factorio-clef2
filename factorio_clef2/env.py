"""Factorio 2.1.25 Headless Environment wrapper (`FactorioEnv`) for Clef-2."""

from __future__ import annotations

import atexit
import copy
import fcntl
import json
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .rcon_client import FactorioRconClient, RconError

DEFAULT_MOD_SRC = Path(__file__).resolve().parent / "mod" / "clef2_agent_0.1.0"
_SERVER_START_LOCK = threading.Lock()


def resolve_factorio_bin() -> Path:
    """Resolve the Factorio headless binary path from `FACTORIO_BIN` or `PATH`."""
    env_bin = os.environ.get("FACTORIO_BIN")
    if env_bin:
        return Path(env_bin).expanduser()
    found = shutil.which("factorio")
    if found:
        return Path(found)
    return Path("factorio")


def resolve_work_root() -> Path:
    """Resolve the per-run working directory root from `FACTORIO_WORK_DIR` or system temp."""
    env_dir = os.environ.get("FACTORIO_WORK_DIR") or os.environ.get("FACTORIO_WORK_ROOT")
    if env_dir:
        return Path(env_dir).expanduser()
    return Path(tempfile.gettempdir()) / "factorio_clef2_runs"


def _headless_install_root(factorio_bin: Path) -> Path | None:
    resolved = factorio_bin.expanduser().resolve()
    if len(resolved.parents) >= 3:
        candidate = resolved.parents[2]
        if candidate != Path("/") and (candidate / "data" / "base").is_dir():
            return candidate
    return None


def resolve_map_gen_template(factorio_bin: Path | None = None) -> Path | None:
    """Resolve optional `map-gen-settings.json` template from env or Factorio install."""
    env_path = os.environ.get("FACTORIO_MAP_GEN_TEMPLATE")
    if env_path:
        p = Path(env_path).expanduser()
        return p if p.is_file() else None
    if factorio_bin is not None:
        root = _headless_install_root(factorio_bin)
        if root is not None:
            example = root / "data" / "map-gen-settings.example.json"
            if example.is_file():
                return example
    return None


def resolve_server_settings_template(factorio_bin: Path | None = None) -> Path | None:
    """Resolve optional `server-settings.json` template from env or Factorio install."""
    env_path = os.environ.get("FACTORIO_SERVER_SETTINGS_TEMPLATE")
    if env_path:
        p = Path(env_path).expanduser()
        return p if p.is_file() else None
    if factorio_bin is not None:
        root = _headless_install_root(factorio_bin)
        if root is not None:
            example = root / "data" / "server-settings.example.json"
            if example.is_file():
                return example
    return None


DEFAULT_FACTORIO_BIN = resolve_factorio_bin()
DEFAULT_WORK_ROOT = resolve_work_root()
DEFAULT_MAP_GEN_TEMPLATE = resolve_map_gen_template(DEFAULT_FACTORIO_BIN)
DEFAULT_SERVER_SETTINGS_TEMPLATE = resolve_server_settings_template(DEFAULT_FACTORIO_BIN)


def _check_port(kind: int, port: int | None) -> int:
    with socket.socket(socket.AF_INET, kind) as sock:
        sock.bind(("127.0.0.1", port or 0))
        return int(sock.getsockname()[1])


def _lua_list(val: Any) -> list[Any]:
    """Normalize Factorio helpers.table_to_json empty Lua table `{}` -> `[]`."""
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, dict) and len(val) == 0:
        return []
    return list(val)


def normalize_state(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize known list/map fields from Lua JSON serialization."""
    state = copy.deepcopy(raw)
    state["nearby_resources"] = _lua_list(state.get("nearby_resources"))
    state["nearby_entities"] = _lua_list(state.get("nearby_entities"))
    if "available_recipes" in state:
        state["available_recipes"] = _lua_list(state.get("available_recipes"))
    if "available_technologies" in state:
        state["available_technologies"] = _lua_list(state.get("available_technologies"))
    if "tech_tree" in state:
        tt = _lua_list(state.get("tech_tree"))
        for entry in tt:
            if isinstance(entry, dict):
                if "prerequisites" in entry:
                    entry["prerequisites"] = _lua_list(entry.get("prerequisites"))
                if "unlocks_recipes" in entry:
                    entry["unlocks_recipes"] = _lua_list(entry.get("unlocks_recipes"))
        state["tech_tree"] = tt
    water = state.get("nearby_water")
    if isinstance(water, dict) and "shoreline_spots" in water:
        water["shoreline_spots"] = _lua_list(water.get("shoreline_spots"))
    lar = state.get("last_action_result")
    if isinstance(lar, dict) and isinstance(lar.get("details"), dict):
        if "blocking_entities" in lar["details"]:
            lar["details"]["blocking_entities"] = _lua_list(lar["details"].get("blocking_entities"))
        if "blocking_obstacles" in lar["details"]:
            lar["details"]["blocking_obstacles"] = _lua_list(lar["details"].get("blocking_obstacles"))

    agent = state.get("agent")
    if isinstance(agent, dict):
        if "crafting_queue" in agent:
            agent["crafting_queue"] = _lua_list(agent.get("crafting_queue"))
        if "inventory" not in agent or not isinstance(agent["inventory"], dict):
            agent["inventory"] = {}

    scenario = state.get("scenario_info")
    if isinstance(scenario, dict) and "delivery_chests" in scenario:
        scenario["delivery_chests"] = _lua_list(scenario.get("delivery_chests"))

    return state


@dataclass
class FactorioEnvConfig:
    factorio_bin: Path = field(default_factory=resolve_factorio_bin)
    work_root: Path = field(default_factory=resolve_work_root)
    mod_src: Path = DEFAULT_MOD_SRC
    mode: str = "freeplay"  # "freeplay" or "scenario"
    scenario: str = "base/supply"  # used when mode == "scenario"
    seed: int = 12345
    map_gen_overrides: dict[str, Any] = field(default_factory=dict)
    enable_space_age: bool = False
    enable_recycler: bool = False  # Pure vanilla by default per A-352 note
    starting_items: str = "none"  # "none" or "scenario"
    pause_when_idle: bool = True
    game_speed: float = 1.0
    udp_port: int | None = None
    rcon_port: int | None = None
    rcon_password: str = field(default_factory=lambda: secrets.token_urlsafe(24), repr=False)
    startup_timeout: float = 25.0
    step_poll_interval: float = 0.02
    step_timeout: float = 90.0
    keep_run_dir: bool = False
    run_id: str | None = None


class FactorioEnv:
    """Manages a Factorio 2.1.25 headless instance controlled via `/clef2` RCON."""

    def __init__(self, config: FactorioEnvConfig | None = None) -> None:
        self.config = config or FactorioEnvConfig()
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_file: Any = None
        self._rcon: FactorioRconClient | None = None
        self._run_dir: Path | None = None
        self._udp_port: int | None = None
        self._rcon_port: int | None = None

    @property
    def run_dir(self) -> Path | None:
        return self._run_dir

    @property
    def log_path(self) -> Path | None:
        if self._run_dir is None:
            return None
        return self._run_dir / "logs" / "factorio_server.log"

    def __enter__(self) -> "FactorioEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _atexit_cleanup(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _prepare_run_dir(self) -> Path:
        run_id = self.config.run_id or f"run_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        if (Path(run_id).name != run_id or run_id in {".", ".."}
                or any(ch in str(Path(self.config.work_root) / run_id) for ch in "\n\r")):
            raise ValueError("run_id must be a single directory name")
        run_dir = Path(self.config.work_root).resolve() / run_id
        headless_root = _headless_install_root(Path(self.config.factorio_bin))
        if headless_root is not None and run_dir.is_relative_to(headless_root):
            raise ValueError("work_root must be outside the headless installation")
        run_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
        self._run_dir = run_dir  # Only remove directories we created ourselves.
        for sub in ("config", "mods", "saves", "logs", "write-data"):
            (run_dir / sub).mkdir(parents=True, exist_ok=True)

        # 1. config.ini (strict isolation away from headless/)
        config_ini = (
            "[path]\n"
            "read-data=__PATH__executable__/../../data\n"
            f"write-data={run_dir / 'write-data'}\n"
        )
        (run_dir / "config" / "config.ini").write_text(config_ini, encoding="utf-8")

        # 2. mods/ isolated snapshot + mod-list.json
        mod_src = Path(self.config.mod_src).resolve()
        if not (mod_src / "info.json").is_file():
            raise FileNotFoundError(f"clef2_agent mod not found at {mod_src}")
        mod_link = run_dir / "mods" / mod_src.name
        shutil.copytree(mod_src, mod_link)
        if self.config.pause_when_idle:
            (mod_link / "bootstrap.lua").write_text("return true\n", encoding="utf-8")

        mod_list = {
            "mods": [
                {"name": "base", "enabled": True},
                {"name": "clef2_agent", "enabled": True},
                {"name": "elevated-rails", "enabled": bool(self.config.enable_space_age)},
                {"name": "quality", "enabled": bool(self.config.enable_space_age)},
                {"name": "recycler", "enabled": bool(self.config.enable_recycler or self.config.enable_space_age)},
                {"name": "space-age", "enabled": bool(self.config.enable_space_age)},
            ]
        }
        (run_dir / "mods" / "mod-list.json").write_text(
            json.dumps(mod_list, indent=2), encoding="utf-8"
        )

        # 3. server-settings.json
        srv_template = resolve_server_settings_template(Path(self.config.factorio_bin))
        if srv_template is not None and srv_template.is_file():
            srv_cfg = json.loads(srv_template.read_text(encoding="utf-8"))
        else:
            srv_cfg = {}
        srv_cfg.update(
            {
                "name": f"Clef-2 Factorio Env ({run_id})",
                "max_players": 0,
                "visibility": {"public": False, "lan": False},
                "require_user_verification": False,
                "auto_pause": False,
                "auto_pause_when_players_connect": False,
                "autosave_interval": 0,
                "allow_commands": "admins-only",
            }
        )
        (run_dir / "server-settings.json").write_text(
            json.dumps(srv_cfg, indent=2), encoding="utf-8"
        )

        # 4. map-gen-settings.json
        map_gen_template = resolve_map_gen_template(Path(self.config.factorio_bin))
        if map_gen_template is not None and map_gen_template.is_file():
            map_gen = json.loads(map_gen_template.read_text(encoding="utf-8"))
        else:
            map_gen = {"width": 0, "height": 0, "starting_points": [{"x": 0, "y": 0}]}
        map_gen["seed"] = self.config.seed
        for k, v in self.config.map_gen_overrides.items():
            map_gen[k] = v
        (run_dir / "map-gen-settings.json").write_text(
            json.dumps(map_gen, indent=2), encoding="utf-8"
        )

        return run_dir

    def _create_freeplay_save(self, run_dir: Path) -> Path:
        save_path = run_dir / "saves" / f"freeplay_seed_{self.config.seed}.zip"
        cmd = [
            str(self.config.factorio_bin),
            "--config",
            str(run_dir / "config" / "config.ini"),
            "--mod-directory",
            str(run_dir / "mods"),
            "--create",
            str(save_path),
            "--map-gen-settings",
            str(run_dir / "map-gen-settings.json"),
        ]
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=60,
            check=False,
        )
        (run_dir / "logs" / "create_map.log").write_text(res.stdout, encoding="utf-8")
        if res.returncode != 0 or not save_path.is_file():
            raise RuntimeError(
                f"Factorio --create failed (rc={res.returncode}):\n{res.stdout[-2000:]}"
            )
        return save_path

    def reset(self) -> dict[str, Any]:
        """Restart the isolated headless server, initialize NPC agent, and return initial state."""
        self.close()

        self._run_dir = None
        atexit.register(self._atexit_cleanup)
        try:
            run_dir = self._prepare_run_dir()
            if self.config.mode == "freeplay":
                args = ["--start-server", str(self._create_freeplay_save(run_dir))]
            elif self.config.mode == "scenario":
                scenario = self.config.scenario
                if scenario in {"base/supply", "base/wave-defense"}:
                    # Scenario storage is private. Add a read-only remote interface
                    # to an isolated copy, retaining the original blueprint and logic.
                    name = scenario.split("/")[1]
                    source = Path(self.config.factorio_bin).resolve().parents[2] / "data/base/scenarios" / name
                    dest = run_dir / "write-data/scenarios" / name
                    shutil.copytree(source, dest)
                    observer = Path(__file__).with_name("scenario_observer.lua")
                    with (dest / "control.lua").open("a", encoding="utf-8") as script:
                        script.write("\n" + observer.read_text(encoding="utf-8"))
                    scenario = name
                args = ["--start-server-load-scenario", scenario]
            else:
                raise ValueError(f"Unsupported mode: {self.config.mode!r}")
            # Serialize port selection through the bind across threads and harness processes.
            # The read-only lock file is shared even when work_root differs.
            with _SERVER_START_LOCK:
                with Path(__file__).open("rb") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    return self._start_server(run_dir, args)
        except BaseException:
            self.close()
            raise

    def _start_server(self, run_dir: Path, args: list[str]) -> dict[str, Any]:
        self._udp_port = _check_port(socket.SOCK_DGRAM, self.config.udp_port)
        self._rcon_port = _check_port(socket.SOCK_STREAM, self.config.rcon_port)
        cmd = [
            str(self.config.factorio_bin),
            "--config",
            str(run_dir / "config" / "config.ini"),
            "--bind",
            f"127.0.0.1:{self._udp_port}",
            "--rcon-bind",
            f"127.0.0.1:{self._rcon_port}",
            "--rcon-password",
            self.config.rcon_password,
            "--mod-directory",
            str(run_dir / "mods"),
            "--server-settings",
            str(run_dir / "server-settings.json"),
        ]

        cmd.extend(args)
        log_path = run_dir / "logs" / "factorio_server.log"
        self._log_file = open(log_path, "wb")
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        # Wait for RCON readiness and verify `/clef2 ping` succeeds on first try
        deadline = time.monotonic() + self.config.startup_timeout
        last_err: Exception | None = None
        client: FactorioRconClient | None = None
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                log_tail = self._read_log_tail()
                raise RuntimeError(
                    f"Factorio server exited early (rc={self._proc.returncode if self._proc else '?'}):\n{log_tail}"
                )
            try:
                client = FactorioRconClient(
                    host="127.0.0.1",
                    port=self._rcon_port,
                    password=self.config.rcon_password,
                    timeout=max(0.001, min(5.0, deadline - time.monotonic())),
                )
                client.connect()
                pong = client.clef2({"cmd": "ping"}, retry_on_disconnect=False)
                if pong.get("ok") is True and not pong.get("bootstrapping"):
                    client.timeout = 5.0
                    self._rcon = client
                    break
                client.close()
                client = None
                time.sleep(0.02)
            except (OSError, RconError) as exc:
                last_err = exc
                if client is not None:
                    client.close()
                    client = None
                time.sleep(0.15)

        if self._rcon is None:
            log_tail = self._read_log_tail()
            raise RuntimeError(
                f"Timed out waiting for Factorio RCON on port {self._rcon_port}: {last_err}\n{log_tail}"
            )

        # Initialize agent NPC character & stepping mode
        init_res = self._rcon.clef2(
            {
                "cmd": "init_agent",
                "starting_items": self.config.starting_items,
                "pause_when_idle": self.config.pause_when_idle,
                "game_speed": self.config.game_speed,
            }
        )
        if not init_res.get("ok"):
            raise RuntimeError(f"init_agent failed: {init_res}")

        return self.get_state()

    def _read_log_tail(self, max_chars: int = 3000) -> str:
        lp = self.log_path
        if lp is None or not lp.is_file():
            return ""
        try:
            text = lp.read_text(encoding="utf-8", errors="replace")
            return text[-max_chars:].replace(self.config.rcon_password, "[redacted]")
        except OSError:
            return ""

    def _require_rcon(self) -> FactorioRconClient:
        if self._rcon is None:
            raise RuntimeError("FactorioEnv is not running. Call reset() first.")
        return self._rcon

    def send_command(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return self._require_rcon().clef2(payload)
        except (RconError, OSError):
            # A lost reply can leave an unobserved action running indefinitely.
            self.close()
            raise

    def get_state(
        self,
        *,
        resource_radius: int | None = None,
        entity_radius: int | None = None,
        include_recipes: bool = True,
        max_entities: int | None = None,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {"cmd": "get_state", "include_recipes": include_recipes}
        if resource_radius is not None:
            req["resource_radius"] = resource_radius
        if entity_radius is not None:
            req["entity_radius"] = entity_radius
        if max_entities is not None:
            req["max_entities"] = max_entities
        raw = self.send_command(req)
        if not raw.get("ok"):
            raise RuntimeError(f"get_state failed: {raw}")
        return normalize_state(raw)

    def get_recipes(
        self,
        *,
        detailed: bool = True,
        filter_substr: str | None = None,
        craftable_only: bool = False,
    ) -> list[Any]:
        req: dict[str, Any] = {
            "cmd": "get_recipes",
            "detailed": detailed,
            "craftable_only": craftable_only,
        }
        if filter_substr:
            req["filter"] = filter_substr
        res = self.send_command(req)
        if not res.get("ok"):
            raise RuntimeError(f"get_recipes failed: {res}")
        return _lua_list(res.get("recipes"))

    def step(
        self,
        action: dict[str, Any],
        *,
        wait_complete: bool = True,
        poll_interval: float | None = None,
        timeout: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute one structured action and optionally wait until `busy == False`.

        Returns `(state, info)` where `info` contains `action_response` and `action_result`.
        """
        payload = dict(action)
        if "cmd" not in payload and "action" in payload:
            payload["cmd"] = payload.pop("action")

        t0 = time.monotonic()
        resp = self.send_command(payload)
        timed_out_wall = False

        started = resp.get("accepted") is True and resp.get("busy") is True
        if wait_complete and started:
            poll_s = poll_interval if poll_interval is not None else self.config.step_poll_interval
            max_wait = timeout if timeout is not None else self.config.step_timeout
            deadline = t0 + max_wait
            while True:
                pong = self.send_command({"cmd": "ping"})
                if not pong.get("ok"):
                    raise RconError(f"Action polling failed: {pong}")
                if not pong.get("busy") or pong.get("action_id") != resp.get("action_id"):
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    stopped = self.send_command({"cmd": "stop_action", "action_id": resp.get("action_id")})
                    timed_out_wall = bool(stopped.get("cancelled_action"))
                    break
                time.sleep(max(0, min(poll_s, remaining)))

        state = self.get_state()
        wall_s = round(time.monotonic() - t0, 4)
        result = state.get("last_action_result") or {}
        if timed_out_wall:
            result = {**result, "ok": False, "status": "timeout", "reason": "wall_timeout"}
        elif not resp.get("ok") or not started:
            result = dict(resp)
            if resp.get("error"):
                result.setdefault("reason", resp["error"])
        elif result.get("action_id") != resp.get("action_id"):
            result = {"ok": False, "status": "pending" if not wait_complete else "unavailable",
                      "reason": "action_result_not_available"}
        info = {
            "action": payload,
            "action_response": resp,
            "action_result": result,
            "wall_seconds": wall_s,
            "wall_timeout": timed_out_wall,
        }
        return state, info

    def close(self) -> None:
        atexit.unregister(self._atexit_cleanup)
        if self._rcon is not None:
            try:
                self._rcon.close()
            except OSError:
                pass
            self._rcon = None

        if self._proc is not None:
            proc = self._proc
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=8.0)
                except (subprocess.TimeoutExpired, ProcessLookupError):
                    proc.kill()
                    proc.wait()
            self._proc = None

        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            finally:
                self._log_file = None

        if self._run_dir is not None and not self.config.keep_run_dir:
            run_dir = self._run_dir
            self._run_dir = None
            shutil.rmtree(run_dir, ignore_errors=True)
