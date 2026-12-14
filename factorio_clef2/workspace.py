"""FactorioBench-style AI Workspace: AI-owned notes, coordinates, and sandboxed Python simulator.

Design principle (Phase 4A):
- Unlike `PersistentEntityRegistryMemory`, `AIWorkspaceMemory` NEVER auto-collects entity or
  resource coordinates from Factorio observations.
- Only explicit AI tool operations (`write_note`, `set_coord`, `delete_coord`, `run_python`)
  executed by System 2 (`Qwen4`) mutate `notes.md` and `coords.json`.
- Both `notes.md` and `coords.json` are surfaced into the observation memory view so
  System 1 (`Clef-2`) can execute rapidly (0 output tokens) using the plan & coordinates
  authored by `Qwen4`.
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from . import factorio_recipes

WORKSPACE_TOOL_NAMES = frozenset(
    {
        "read_notes",
        "write_note",
        "set_coord",
        "delete_coord",
        "run_python",
    }
)

MAX_NOTES_BYTES = 16 * 1024
MAX_COORDS_ENTRIES = 64
MAX_STDOUT_CHARS = 8192
MAX_STDERR_CHARS = 4096

# Sandboxed Python bootstrap executed inside an isolated subprocess.
# Enforces memory/CPU/fsize rlimits, disables network & subprocess spawning, and confines
# all file writes/mutations strictly inside WORKSPACE_ROOT.
_SANDBOX_BOOTSTRAP = textwrap.dedent(
    """\
    import builtins
    import io
    import os
    import pathlib
    import resource
    import sys

    _WS_ROOT = pathlib.Path(os.environ["FACTORIO_AI_WORKSPACE_ROOT"]).resolve()
    _MAX_MEM = int(os.environ.get("FACTORIO_AI_PY_MEM_BYTES", str(512 * 1024 * 1024)))
    _MAX_CPU = int(os.environ.get("FACTORIO_AI_PY_CPU_SECS", "3"))
    _MAX_FSIZE = int(os.environ.get("FACTORIO_AI_PY_FSIZE_BYTES", str(1024 * 1024)))

    try:
        resource.setrlimit(resource.RLIMIT_AS, (_MAX_MEM, _MAX_MEM))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (_MAX_CPU, _MAX_CPU + 1))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (_MAX_FSIZE, _MAX_FSIZE))
    except (ValueError, OSError):
        pass

    def _is_within_ws(path_like) -> bool:
        try:
            p = pathlib.Path(os.fspath(path_like))
            if not p.is_absolute():
                p = pathlib.Path.cwd() / p
            resolved = p.resolve()
            return resolved == _WS_ROOT or _WS_ROOT in resolved.parents
        except Exception:
            return False

    def _assert_write_allowed(path_like) -> None:
        if not _is_within_ws(path_like):
            raise PermissionError(
                f"Write outside AI workspace is forbidden: {path_like!r}"
            )

    _orig_open = builtins.open
    _orig_io_open = io.open
    _orig_os_open = os.open

    def _mode_writes(mode) -> bool:
        m = str(mode or "r")
        return any(ch in m for ch in ("w", "a", "x", "+"))

    def _guarded_open(file, mode="r", *args, **kwargs):
        if not isinstance(file, int) and _mode_writes(mode):
            _assert_write_allowed(file)
        return _orig_open(file, mode, *args, **kwargs)

    def _guarded_io_open(file, mode="r", *args, **kwargs):
        if not isinstance(file, int) and _mode_writes(mode):
            _assert_write_allowed(file)
        return _orig_io_open(file, mode, *args, **kwargs)

    _WRITE_FLAGS = (
        getattr(os, "O_WRONLY", 1)
        | getattr(os, "O_RDWR", 2)
        | getattr(os, "O_CREAT", 64)
        | getattr(os, "O_TRUNC", 512)
        | getattr(os, "O_APPEND", 1024)
    )

    def _guarded_os_open(path, flags, *args, **kwargs):
        if flags & _WRITE_FLAGS:
            _assert_write_allowed(path)
        return _orig_os_open(path, flags, *args, **kwargs)

    builtins.open = _guarded_open
    io.open = _guarded_io_open
    os.open = _guarded_os_open

    for _fn_name in ("remove", "unlink", "rmdir", "mkdir", "makedirs", "truncate", "chmod"):
        _orig_fn = getattr(os, _fn_name, None)
        if _orig_fn is not None:
            def _make_single(orig):
                def _wrapped(path, *a, **kw):
                    _assert_write_allowed(path)
                    return orig(path, *a, **kw)
                return _wrapped
            setattr(os, _fn_name, _make_single(_orig_fn))

    for _fn_name in ("rename", "replace", "link", "symlink"):
        _orig_fn = getattr(os, _fn_name, None)
        if _orig_fn is not None:
            def _make_pair(orig):
                def _wrapped(src, dst, *a, **kw):
                    _assert_write_allowed(src)
                    _assert_write_allowed(dst)
                    return orig(src, dst, *a, **kw)
                return _wrapped
            setattr(os, _fn_name, _make_pair(_orig_fn))

    # Block subprocess execution & network sockets inside simulation sandbox.
    _BLOCKED_MODULES = frozenset({"subprocess", "socket", "urllib", "http", "ftplib", "smtplib", "ctypes", "multiprocessing"})
    _orig_import = builtins.__import__

    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        top = str(name).split(".", 1)[0]
        if top in _BLOCKED_MODULES:
            raise ImportError(f"Module {top!r} is disabled in the Factorio Python sandbox")
        return _orig_import(name, globals, locals, fromlist, level)

    builtins.__import__ = _guarded_import
    for _danger in ("system", "popen", "fork", "forkpty", "execl", "execle", "execlp", "execv", "execve", "execvp", "execvpe", "posix_spawn", "posix_spawnp"):
        if hasattr(os, _danger):
            def _blocked(*_a, _n=_danger, **_kw):
                raise PermissionError(f"os.{_n} is disabled in the Factorio Python sandbox")
            setattr(os, _danger, _blocked)

    # Pre-bind factorio_recipes and common helpers at top level to avoid NameError.
    import factorio_recipes  # noqa: E402

    _code = sys.stdin.read()
    _globals = {
        "__name__": "__main__",
        "__builtins__": builtins,
        "factorio_recipes": factorio_recipes,
        "RECIPES": factorio_recipes.RECIPES,
        "SMELTING": factorio_recipes.SMELTING,
        "ENTITIES": factorio_recipes.ENTITIES,
        "RAW_RESOURCES": factorio_recipes.RAW_RESOURCES,
        "FUEL_ENERGY_MJ": factorio_recipes.FUEL_ENERGY_MJ,
        "TRIGGER_TECHNOLOGIES": factorio_recipes.TRIGGER_TECHNOLOGIES,
        "SCIENCE_TECHNOLOGIES": factorio_recipes.SCIENCE_TECHNOLOGIES,
        "total_raw_materials": factorio_recipes.total_raw_materials,
        "smelting_plan": factorio_recipes.smelting_plan,
        "check_grid_overlap": factorio_recipes.check_grid_overlap,
        "drill_drop_position": factorio_recipes.drill_drop_position,
        "drill_drop_tile": factorio_recipes.drill_drop_tile,
        "adjacent_furnace_center": factorio_recipes.adjacent_furnace_center,
        "is_drill_feeding_furnace": factorio_recipes.is_drill_feeding_furnace,
        "unlock_requirements": factorio_recipes.unlock_requirements,
        "offshore_pump_output_tile": factorio_recipes.offshore_pump_output_tile,
        "steam_power_layout": factorio_recipes.steam_power_layout,
        "steam_power_piped_layout": factorio_recipes.steam_power_piped_layout,
        "boiler_steam_engine_center": factorio_recipes.boiler_steam_engine_center,
        "inserter_positions": factorio_recipes.inserter_positions,
        "inserter_direction_for_transfer": factorio_recipes.inserter_direction_for_transfer,
        "is_entity_in_pole_supply": factorio_recipes.is_entity_in_pole_supply,
        "can_poles_connect": factorio_recipes.can_poles_connect,
        "red_science_auto_layout": factorio_recipes.red_science_auto_layout,
        "green_science_auto_layout": factorio_recipes.green_science_auto_layout,
        "green_science_material_budget": factorio_recipes.green_science_material_budget,
    }
    exec(compile(_code, "<ai_workspace_python>", "exec"), _globals, _globals)
    """
)


@dataclass(frozen=True)
class PythonExecResult:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_ms: float
    code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "elapsed_ms": self.elapsed_ms,
            "code": self.code,
        }


class AIWorkspace:
    """Episode-isolated AI-owned workspace (`notes.md`, `coords.json`, sandboxed `run_python`)."""

    def __init__(
        self,
        root_dir: str | Path | None = None,
        *,
        python_timeout_s: float = 3.0,
        python_memory_mb: int = 512,
        max_notes_bytes: int = MAX_NOTES_BYTES,
        max_coords: int = MAX_COORDS_ENTRIES,
    ) -> None:
        if python_timeout_s <= 0:
            raise ValueError("python_timeout_s must be positive")
        if python_memory_mb < 64:
            raise ValueError("python_memory_mb must be >= 64")
        self._temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
        if root_dir is None:
            self._temp_dir_obj = tempfile.TemporaryDirectory(prefix="factorio_ai_ws_")
            self.root_dir = Path(self._temp_dir_obj.name).resolve()
        else:
            self.root_dir = Path(root_dir).resolve()
            self.root_dir.mkdir(parents=True, exist_ok=True)

        self.python_timeout_s = float(python_timeout_s)
        self.python_memory_bytes = int(python_memory_mb) * 1024 * 1024
        self.max_notes_bytes = int(max_notes_bytes)
        self.max_coords = int(max_coords)

        self.notes_path = self.root_dir / "notes.md"
        self.coords_path = self.root_dir / "coords.json"
        self._recipe_mod_dir = Path(factorio_recipes.__file__).resolve().parent
        self._step_python_runs: list[dict[str, Any]] = []
        self._step_tool_trace: list[dict[str, Any]] = []
        self.reset()

    def close(self) -> None:
        if self._temp_dir_obj is not None:
            self._temp_dir_obj.cleanup()
            self._temp_dir_obj = None

    def reset(self) -> None:
        """Reset workspace files for a fresh episode (always starts completely empty)."""
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.notes_path.write_text("", encoding="utf-8")
        self.coords_path.write_text("{}", encoding="utf-8")
        self._step_python_runs = []
        self._step_tool_trace = []

    def begin_step(self) -> None:
        """Clear per-step tool & Python run buffers before System 2 executes."""
        self._step_python_runs = []
        self._step_tool_trace = []

    def get_step_python_runs(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._step_python_runs]

    def get_step_tool_trace(self) -> list[dict[str, Any]]:
        return [dict(t) for t in self._step_tool_trace]

    # -- Notes ---------------------------------------------------------------

    def read_notes(self) -> str:
        if not self.notes_path.is_file():
            return ""
        return self.notes_path.read_text(encoding="utf-8")

    def write_note(self, content: str, *, mode: str = "append") -> str:
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        if mode not in {"append", "replace"}:
            raise ValueError(f"Unsupported write_note mode: {mode!r} (expected 'append' or 'replace')")
        cleaned = content.strip()
        if mode == "replace":
            new_text = cleaned + ("\n" if cleaned else "")
        else:
            existing = self.read_notes()
            if not cleaned:
                new_text = existing
            elif existing and not existing.endswith("\n"):
                new_text = existing + "\n" + cleaned + "\n"
            else:
                new_text = existing + cleaned + "\n"
        encoded = new_text.encode("utf-8")
        if len(encoded) > self.max_notes_bytes:
            # Keep the most recent tail within max_notes_bytes cleanly on UTF-8 boundary.
            trimmed = encoded[-self.max_notes_bytes :].decode("utf-8", errors="ignore")
            new_text = trimmed
        self.notes_path.write_text(new_text, encoding="utf-8")
        return new_text

    # -- Coords (strictly AI-authored, never auto-populated by harness) ------

    def get_coords(self) -> dict[str, dict[str, Any]]:
        if not self.coords_path.is_file():
            return {}
        try:
            data = json.loads(self.coords_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(data, dict):
            return {}
        out: dict[str, dict[str, Any]] = {}
        for k, v in data.items():
            if isinstance(k, str) and isinstance(v, Mapping) and "x" in v and "y" in v:
                out[k] = dict(v)
        return out

    def _save_coords(self, coords: Mapping[str, Mapping[str, Any]]) -> None:
        self.coords_path.write_text(
            json.dumps(coords, indent=2, ensure_ascii=False, sort_keys=True),
            encoding="utf-8",
        )

    def set_coord(
        self,
        label: str,
        x: float,
        y: float,
        *,
        kind: str = "point",
        unit_number: int | None = None,
        note: str = "",
        step_idx: int | None = None,
        tick: int | None = None,
    ) -> dict[str, Any]:
        if not isinstance(label, str) or not label.strip():
            raise ValueError("label must be a non-empty string")
        key = label.strip()[:64]
        if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            raise ValueError("x and y must be finite numbers")
        xf, yf = float(x), float(y)
        if not (math.isfinite(xf) and math.isfinite(yf)):
            raise ValueError("x and y must be finite numbers")
        if abs(xf) > 1_000_000 or abs(yf) > 1_000_000:
            raise ValueError("x and y out of range")

        coords = self.get_coords()
        if key not in coords and len(coords) >= self.max_coords:
            raise ValueError(f"coords.json limit ({self.max_coords}) reached; delete an entry first")

        entry: dict[str, Any] = {
            "x": round(xf, 2),
            "y": round(yf, 2),
            "kind": str(kind or "point").strip()[:32],
        }
        if unit_number is not None:
            if isinstance(unit_number, bool) or not isinstance(unit_number, int) or unit_number < 0:
                raise ValueError("unit_number must be a non-negative integer")
            entry["unit_number"] = unit_number
        if note:
            entry["note"] = str(note).strip()[:160]
        if step_idx is not None:
            entry["updated_step"] = int(step_idx)
        if tick is not None:
            entry["updated_tick"] = int(tick)

        coords[key] = entry
        self._save_coords(coords)
        return dict(entry)

    def delete_coord(self, label: str) -> bool:
        if not isinstance(label, str) or not label.strip():
            raise ValueError("label must be a non-empty string")
        key = label.strip()
        coords = self.get_coords()
        existed = key in coords
        if existed:
            coords.pop(key, None)
            self._save_coords(coords)
        return existed

    # -- Sandboxed Python simulator ------------------------------------------

    def run_python(self, code: str, *, timeout_s: float | None = None) -> PythonExecResult:
        """Execute AI Python code in an isolated, resource-limited, workspace-confined subprocess."""
        if not isinstance(code, str) or not code.strip():
            raise ValueError("code must be a non-empty string")
        effective_timeout = float(timeout_s) if timeout_s is not None else self.python_timeout_s
        if effective_timeout <= 0:
            raise ValueError("timeout_s must be positive")

        # Provide only a minimal clean environment with PYTHONPATH pointing to factorio_recipes.
        sandbox_env: dict[str, str] = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.root_dir),
            "TMPDIR": str(self.root_dir),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(self._recipe_mod_dir),
            "FACTORIO_AI_WORKSPACE_ROOT": str(self.root_dir),
            "FACTORIO_AI_PY_MEM_BYTES": str(self.python_memory_bytes),
            "FACTORIO_AI_PY_CPU_SECS": str(max(1, int(math.ceil(effective_timeout)))),
            "FACTORIO_AI_PY_FSIZE_BYTES": str(1024 * 1024),
        }

        t0 = time.monotonic()
        proc = subprocess.Popen(
            [sys.executable, "-c", _SANDBOX_BOOTSTRAP],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(self.root_dir),
            env=sandbox_env,
            text=True,
            start_new_session=True,
        )
        timed_out = False
        try:
            stdout, stderr = proc.communicate(input=code, timeout=effective_timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                stdout, stderr = proc.communicate(timeout=2.0)
            except Exception:
                stdout, stderr = "", ""
            stderr = (stderr + f"\nTimeoutExpired: exceeded {effective_timeout:.2f}s").strip()
            rc = -9
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

        if len(stdout) > MAX_STDOUT_CHARS:
            stdout = stdout[:MAX_STDOUT_CHARS] + "\n...[stdout truncated]"
        if len(stderr) > MAX_STDERR_CHARS:
            stderr = stderr[:MAX_STDERR_CHARS] + "\n...[stderr truncated]"

        result = PythonExecResult(
            ok=(not timed_out and rc == 0),
            returncode=int(rc),
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            elapsed_ms=elapsed_ms,
            code=code,
        )
        self._step_python_runs.append(result.to_dict())
        return result

    # -- Unified tool dispatcher for System 2 (Qwen4) ------------------------

    def execute_tool(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None = None,
        *,
        step_idx: int | None = None,
        tick: int | None = None,
    ) -> dict[str, Any]:
        """Dispatch a workspace tool call and return a compact JSON-serializable result."""
        params = dict(args or {})
        name = str(tool_name or "").strip()
        t0 = time.monotonic()
        try:
            if name == "read_notes":
                out: dict[str, Any] = {
                    "ok": True,
                    "notes": self.read_notes(),
                    "coords": self.get_coords(),
                }
            elif name == "write_note":
                content = params.get("content", params.get("note", ""))
                mode = str(params.get("mode", "append"))
                updated = self.write_note(content, mode=mode)
                out = {"ok": True, "mode": mode, "notes_length": len(updated)}
            elif name == "set_coord":
                entry = self.set_coord(
                    label=params["label"],
                    x=params["x"],
                    y=params["y"],
                    kind=str(params.get("kind", "point")),
                    unit_number=params.get("unit_number"),
                    note=str(params.get("note", "")),
                    step_idx=step_idx,
                    tick=tick,
                )
                out = {"ok": True, "label": str(params["label"]).strip(), "entry": entry}
            elif name == "delete_coord":
                deleted = self.delete_coord(params["label"])
                out = {"ok": True, "label": str(params["label"]).strip(), "deleted": deleted}
            elif name == "run_python":
                res = self.run_python(params["code"])
                out = {
                    "ok": res.ok,
                    "returncode": res.returncode,
                    "timed_out": res.timed_out,
                    "elapsed_ms": res.elapsed_ms,
                    "stdout": res.stdout,
                    "stderr": res.stderr,
                }
            else:
                out = {"ok": False, "error": f"Unknown workspace tool: {name!r}"}
        except (KeyError, ValueError, TypeError, PermissionError, OSError) as exc:
            out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        trace_entry = {
            "tool": name,
            "args": params,
            "ok": bool(out.get("ok")),
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "result": out,
        }
        self._step_tool_trace.append(trace_entry)
        return out


# ---------------------------------------------------------------------------
# AIWorkspaceMemory (MemoryHarness without harness auto-collection of coords)
# ---------------------------------------------------------------------------


def _dict_delta(prev: dict[str, Any], curr: dict[str, Any]) -> dict[str, int]:
    keys = set(prev.keys()) | set(curr.keys())
    diff: dict[str, int] = {}
    for k in sorted(keys):
        d = int(curr.get(k, 0)) - int(prev.get(k, 0))
        if d != 0:
            diff[k] = d
    return diff


class AIWorkspaceMemory:
    """FactorioBench-style MemoryHarness backed by an `AIWorkspace`.

    Crucial behavioral contract:
    - Does NOT auto-collect `known_entities` or `known_resources` from observations.
    - Supplies ONLY:
      1. `ai_notes`: contents of `workspace.notes.md` (AI-authored)
      2. `ai_coords`: contents of `workspace.coords.json` (AI-authored)
      3. `recent_steps`, `last_diff`, `plan_notes`, `goal`
    - In 2-model Hybrid v3, System 2 (`Qwen4`) writes to `AIWorkspace`, and `render_for_prompt()`
      passes `ai_notes` & `ai_coords` straight into System 1 (`Clef-2`)'s `/v1/systemone` state!
    """

    def __init__(
        self,
        workspace: AIWorkspace | None = None,
        *,
        window_size: int = 4,
        max_plan_notes: int = 8,
        max_prompt_notes_chars: int = 2000,
    ) -> None:
        if window_size < 0 or max_plan_notes < 0 or max_prompt_notes_chars < 0:
            raise ValueError("Memory limits must be non-negative")
        self.workspace: AIWorkspace = workspace if workspace is not None else AIWorkspace()
        self.name = f"ai_workspace_{window_size}"
        self.window_size = window_size
        self.max_plan_notes = max_plan_notes
        self.max_prompt_notes_chars = max_prompt_notes_chars
        self._goal: str = ""
        self._history: list[dict[str, Any]] = []
        self._plan_notes: list[str] = []
        self._prev_inv: dict[str, int] = {}
        self._prev_prod: dict[str, int] = {}
        self._last_diff: dict[str, Any] = {}

    def reset(self, initial_state: dict[str, Any], goal: str = "") -> None:
        self._goal = goal
        self._history = []
        self._plan_notes = []
        self._prev_inv = dict((initial_state.get("agent") or {}).get("inventory") or {})
        self._prev_prod = dict((initial_state.get("production_stats") or {}).get("produced") or {})
        self._last_diff = {"inventory_delta": {}, "produced_delta": {}}
        self.workspace.reset()

    def record_step(self, step_record: dict[str, Any], next_state: dict[str, Any]) -> None:
        # Intentionally NEVER extracts coordinates/entities into coords.json!
        curr_inv = dict((next_state.get("agent") or {}).get("inventory") or {})
        curr_prod = dict((next_state.get("production_stats") or {}).get("produced") or {})
        self._last_diff = {
            "inventory_delta": _dict_delta(self._prev_inv, curr_inv),
            "produced_delta": _dict_delta(self._prev_prod, curr_prod),
            "tick_delta": step_record.get("tick_delta", 0),
        }
        self._prev_inv = curr_inv
        self._prev_prod = curr_prod
        if self.window_size:
            self._history.append(step_record)
            del self._history[: -self.window_size]

    def get_recent_history(self) -> list[dict[str, Any]]:
        if self.window_size <= 0:
            return []
        return list(self._history[-self.window_size :])

    def get_last_diff(self) -> dict[str, Any]:
        return dict(self._last_diff)

    def get_plan_notes(self) -> list[str]:
        return list(self._plan_notes)

    def add_plan_note(self, note: str) -> None:
        cleaned = note.strip()
        if not cleaned or not self.max_plan_notes:
            return
        self._plan_notes.append(cleaned)
        if len(self._plan_notes) > self.max_plan_notes:
            self._plan_notes = self._plan_notes[-self.max_plan_notes :]

    def get_ai_coords(self) -> dict[str, dict[str, Any]]:
        """Return ONLY coordinates explicitly recorded by the AI in `coords.json`."""
        return self.workspace.get_coords()

    def get_ai_notes(self) -> str:
        """Return ONLY notes explicitly written by the AI in `notes.md`."""
        return self.workspace.read_notes()

    def render_for_prompt(self) -> dict[str, Any]:
        recent = [
            {
                "step": h["step"],
                "action": h["action"],
                "ok": (h.get("action_result") or {}).get("ok"),
                "reason": (h.get("action_result") or {}).get("reason"),
                "tick_delta": h.get("tick_delta"),
            }
            for h in self.get_recent_history()
        ]
        notes = self.workspace.read_notes().strip()
        if self.max_prompt_notes_chars and len(notes) > self.max_prompt_notes_chars:
            notes = "...[older notes omitted]\n" + notes[-self.max_prompt_notes_chars :]
        return {
            "memory_mode": "ai_workspace",
            "goal": self._goal,
            "ai_notes": notes,
            "ai_coords": self.workspace.get_coords(),
            "plan_notes": self.get_plan_notes(),
            "last_diff": self.get_last_diff(),
            "recent_steps": recent,
        }


WORKSPACE_TOOLS_PROMPT_ADDENDUM = """
You also have an AI-owned persistent workspace (`notes.md` and `coords.json`) and a sandboxed Python simulator (`run_python`, where `factorio_recipes` and its helpers are pre-imported: `RECIPES`, `SMELTING`, `ENTITIES`, `RAW_RESOURCES`, `TRIGGER_TECHNOLOGIES`, `SCIENCE_TECHNOLOGIES`, `total_raw_materials(item, count=1, inventory={...})`, `smelting_plan(product, count)`, `check_grid_overlap(placements)`, `drill_drop_position(dx, dy, direction)`, `drill_drop_tile(dx, dy, direction)`, `adjacent_furnace_center(dx, dy, direction)`, `is_drill_feeding_furnace(drill, furnace)`, `unlock_requirements(recipe)`, `offshore_pump_output_tile(pump_x, pump_y, pump_dir)`, `steam_power_layout(pump_x, pump_y, pump_dir)`, `steam_power_piped_layout(pump_x, pump_y, pump_dir, pipe_run=0)`, `boiler_steam_engine_center(bx, by, bdir)`, `inserter_positions(ix, iy, dir)`, `inserter_direction_for_transfer(src_pos, dst_pos)`, `is_entity_in_pole_supply(px, py, ex, ey, entity_name=...)`, `can_poles_connect(ax, ay, bx, by)`, `red_science_auto_layout(lab_x, lab_y, side=...)`, `green_science_auto_layout(lab_x, lab_y, side=...)`, `green_science_material_budget(green_packs=10)`).
IMPORTANT:
- The harness does NOT auto-record coordinates for you. Whenever you place or observe an important structure (e.g., furnace, drill, pump, boiler, lab, assembler, chest) or ore/water patch not yet in `ai_coords`, record it with `set_coord` so both your future steps and System 1 (`Clef-2`) can return even from >64 tiles away.
- In Factorio 2.1.25, check `tech_tree` in the observation (or `unlock_requirements(recipe)` in `run_python`) whenever a target recipe is locked! Early trigger technologies unlock automatically once their trigger craft/smelt counts are reached (e.g. `steam-power` requires producing 50 `iron-plate`, `electronics` requires producing 10 `copper-plate`, and `automation-science-pack` requires crafting 1 `lab` after both prerequisites). Researching `automation` (10 `automation-science-pack`) unlocks `assembling-machine-1`; researching `logistic-science-pack` (75 `automation-science-pack`, 5s each) unlocks `logistic-science-pack` (recipe: `1 transport-belt + 1 inserter`) and immediately unlocks green-science technologies `landfill`, `circuit-network`, and `toolbelt` (each uses both `automation-science-pack` + `logistic-science-pack`).
- For steam power diagnostics, inspect `fluids` (water/steam amount & temperature) on `offshore-pump`, `boiler`, `steam-engine`, and `pipe`, plus `electric_connected` / `electric_network_id` / `power_output_kw` on `steam-engine` and `lab`: a `boiler` with empty `fluids` is NOT receiving water from an `offshore-pump`, a `steam-engine` with empty `fluids` is NOT receiving steam from a fueled `boiler`, and a `lab` with `electric_connected: false` needs a `small-electric-pole` connecting it to the `steam-engine`'s `electric_network_id`.
- For multi-step crafting or when a target recipe is not yet craftable, use `run_python` with `total_raw_materials(target, count, inventory=...)` or `green_science_material_budget(...)` to compute exact missing raw ingredients before choosing an action, and record concise plans in `write_note`. Use larger batch candidates (`mine_nearest x15/x25`, bulk `insert_item`/`take_item`, bulk `craft x5/x10`, and parallel furnaces/labs) when gathering large quantities.
- For exact 2D placement (e.g. aligning a `stone-furnace` with a `burner-mining-drill` output drop tile, aligning `offshore-pump` -> `boiler` -> `steam-engine` -> `small-electric-pole` + `lab`, or laying out automated science cells with `red_science_auto_layout` / `green_science_auto_layout`), use `run_python`. Note: in Factorio 2.1 `inserter` `direction` points toward the PICKUP side (verify with `inserter_direction_for_transfer`). You may select a matching `candidate_index`, OR (when placing a held item at exact coordinates/direction) reply directly with `{"cmd":"place_entity","item":"<held_item>","x":<float>,"y":<float>,"direction":"north|east|south|west","find_non_colliding":false,"plan_note":"<subgoal>"}`.
- If a previous `place_entity` failed with `cannot_place_entity` because natural obstacles (trees or rocks in `blocking_entities` / `blocking_obstacles`) block the site, select a `clear_obstacles` candidate (or reply `{"cmd":"clear_obstacles","x":<float>,"y":<float>,"radius":4.0,"max_count":8,"plan_note":"<subgoal>"}`) to walk over and chop/mine them naturally (gaining wood/stone/coal) before retrying placement. Otherwise NEVER retry the exact same blocked coordinate; pick an alternative candidate, step aside, or compute a clear non-colliding coordinate with `run_python`.
To invoke a workspace tool before choosing your final game action, reply with ONLY ONE JSON object of the form:
- {"tool": "read_notes", "args": {}}
- {"tool": "write_note", "args": {"content": "<plan/observations>", "mode": "append"|"replace"}}
- {"tool": "set_coord", "args": {"label": "<short_name>", "x": <float>, "y": <float>, "kind": "furnace|drill|ore|water|power|lab|assembler|chest|base|point", "unit_number": <optional int>, "note": "<optional>"}}
- {"tool": "delete_coord", "args": {"label": "<short_name>"}}
- {"tool": "run_python", "args": {"code": "<python snippet>"}}
After receiving TOOL_RESULT (or immediately when no tool is needed), reply with your final action JSON object (with `candidate_index` as an unquoted JSON integer, e.g. `0`, never `"0"`)."""
