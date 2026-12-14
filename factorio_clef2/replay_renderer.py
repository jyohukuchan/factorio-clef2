"""Headless 2D top-down replay renderer (self-contained HTML5 Canvas + H.264 MP4).

Supports both:
- Legacy Factorio A-372 trajectory JSON files (reconstructing entity/resource/milestone
  state step-by-step from `initial_state`, `final_state`, `memory_summary`, and `steps`).
- Phase 4A trajectories with per-step `snapshot` payloads (nearby entities/resources,
  AI-owned `notes.md` & `coords.json`, Python simulator execution logs, Clef-2 S1
  confidence/stuck telemetry, and Qwen4 S2 reasoning traces).

CPU-only: renders MP4 frames with Pillow and encodes H.264 (`yuv420p`) via `ffmpeg`.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# FFmpeg / FFprobe discovery (explicit arg, env vars, and PATH)
# ---------------------------------------------------------------------------


def _infer_lib_dir(binary: Path) -> Path | None:
    env_lib = os.environ.get("FFMPEG_LIB_DIR")
    if env_lib:
        p = Path(env_lib).expanduser()
        if p.is_dir():
            return p
    sibling = binary.parent.parent / "lib" / "x86_64-linux-gnu"
    return sibling if sibling.is_dir() else None


def _make_ffmpeg_env(lib_dir: Path | None) -> dict[str, str]:
    env = dict(os.environ)
    if lib_dir is not None and lib_dir.is_dir():
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev}" if prev else str(lib_dir)
    return env


def _probe_binary_works(binary: Path, args: Sequence[str], lib_dir: Path | None = None) -> bool:
    if not binary.is_file() or not os.access(binary, os.X_OK):
        return False
    try:
        res = subprocess.run(
            [str(binary), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_make_ffmpeg_env(lib_dir),
            timeout=5.0,
            check=False,
        )
        return res.returncode == 0
    except OSError:
        return False


def _ffmpeg_has_h264(binary: Path, lib_dir: Path | None = None) -> bool:
    if not binary.is_file() or not os.access(binary, os.X_OK):
        return False
    try:
        res = subprocess.run(
            [str(binary), "-hide_banner", "-encoders"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=_make_ffmpeg_env(lib_dir),
            timeout=5.0,
            check=False,
        )
        return res.returncode == 0 and "libx264" in res.stdout
    except OSError:
        return False


def find_ffmpeg_binary(explicit: str | Path | None = None) -> tuple[Path, dict[str, str]]:
    """Locate an H.264-capable `ffmpeg` binary and return `(path, env)`."""
    candidates: list[tuple[Path, Path | None]] = []
    if explicit is not None:
        p = Path(explicit).expanduser()
        candidates.append((p, _infer_lib_dir(p)))
    env_bin = os.environ.get("FFMPEG_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        candidates.append((p, _infer_lib_dir(p)))
    which_bin = shutil.which("ffmpeg")
    if which_bin:
        p = Path(which_bin)
        candidates.append((p, _infer_lib_dir(p)))

    for bin_path, lib_dir in candidates:
        if _ffmpeg_has_h264(bin_path, lib_dir):
            return bin_path, _make_ffmpeg_env(lib_dir)

    raise RuntimeError(
        "No H.264-capable `ffmpeg` binary (with libx264) found on PATH or FFMPEG_BIN. "
        "Install ffmpeg or pass --ffmpeg / set FFMPEG_BIN."
    )


def find_ffprobe_binary(explicit: str | Path | None = None) -> tuple[Path, dict[str, str]]:
    """Locate a working `ffprobe` binary and return `(path, env)`."""
    candidates: list[tuple[Path, Path | None]] = []
    if explicit is not None:
        p = Path(explicit).expanduser()
        candidates.append((p, _infer_lib_dir(p)))
    env_bin = os.environ.get("FFPROBE_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        candidates.append((p, _infer_lib_dir(p)))
    which_bin = shutil.which("ffprobe")
    if which_bin:
        p = Path(which_bin)
        candidates.append((p, _infer_lib_dir(p)))

    for bin_path, lib_dir in candidates:
        if _probe_binary_works(bin_path, ["-version"], lib_dir):
            return bin_path, _make_ffmpeg_env(lib_dir)

    raise RuntimeError("No working `ffprobe` binary found on PATH or FFPROBE_BIN.")


def probe_mp4(mp4_path: str | Path, *, ffprobe_path: str | Path | None = None) -> dict[str, Any]:
    """Run `ffprobe` on an MP4 file and return parsed JSON metadata."""
    ffprobe_bin, env = find_ffprobe_binary(ffprobe_path)
    res = subprocess.run(
        [
            str(ffprobe_bin),
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(mp4_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=15.0,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {mp4_path}: {res.stderr.strip()}")
    return json.loads(res.stdout)


# ---------------------------------------------------------------------------
# Trajectory normalization (backwards-compatible with A-372 + rich Phase 4A)
# ---------------------------------------------------------------------------

RESOURCE_COLORS_HEX: dict[str, str] = {
    "iron-ore": "#6aa3d8",
    "copper-ore": "#e08244",
    "coal": "#545b69",
    "stone": "#c9ba8e",
    "uranium-ore": "#70e05a",
    "crude-oil": "#a45de0",
    "wood": "#5d9e58",
}

ENTITY_COLORS_HEX: dict[str, str] = {
    "furnace": "#f08c3a",
    "drill": "#56c2d6",
    "chest": "#d9534f",
    "belt": "#d6b849",
    "inserter": "#e6ca52",
    "assembler": "#6699e6",
    "lab": "#9b78f0",
    "power": "#4cc48a",
    "other": "#98a3b8",
}


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _classify_entity(name: str, etype: str = "") -> str:
    n = (name or "").lower()
    t = (etype or "").lower()
    if "furnace" in n or t == "furnace":
        return "furnace"
    if "drill" in n or t == "mining-drill":
        return "drill"
    if "chest" in n or t == "container":
        return "chest"
    if "belt" in n or "splitter" in n or "belt" in t:
        return "belt"
    if "inserter" in n or t == "inserter":
        return "inserter"
    if "assembling" in n or t == "assembling-machine":
        return "assembler"
    if "lab" in n or t == "lab":
        return "lab"
    if any(k in n for k in ("boiler", "steam", "pole", "pump")):
        return "power"
    return "other"


def _clean_pos(pos: Any) -> dict[str, float] | None:
    if isinstance(pos, Mapping) and "x" in pos and "y" in pos:
        try:
            x, y = float(pos["x"]), float(pos["y"])
            if math.isfinite(x) and math.isfinite(y):
                return {"x": round(x, 2), "y": round(y, 2)}
        except (TypeError, ValueError):
            return None
    return None


def _normalize_resource_entry(raw: Mapping[str, Any]) -> dict[str, Any] | None:
    name = str(raw.get("name") or "")
    if not name:
        return None
    nearest = _clean_pos(raw.get("nearest"))
    center = _clean_pos(raw.get("center")) or nearest
    if center is None:
        return None
    if nearest is None:
        nearest = center
    out: dict[str, Any] = {
        "name": name,
        "nearest": nearest,
        "center": center,
    }
    if raw.get("total_amount") is not None:
        try:
            out["total_amount"] = int(raw["total_amount"])
        except (TypeError, ValueError):
            pass
    if raw.get("distance") is not None:
        try:
            out["distance"] = round(float(raw["distance"]), 2)
        except (TypeError, ValueError):
            pass
    return out


def _normalize_entity_entry(raw: Mapping[str, Any]) -> dict[str, Any] | None:
    pos = _clean_pos(raw.get("position"))
    if pos is None:
        return None
    name = str(raw.get("name") or "entity")
    etype = str(raw.get("type") or "")
    if etype == "character":
        return None
    out: dict[str, Any] = {
        "name": name,
        "type": etype,
        "kind": _classify_entity(name, etype),
        "position": pos,
    }
    if raw.get("unit_number") is not None:
        try:
            out["unit_number"] = int(raw["unit_number"])
        except (TypeError, ValueError):
            pass
    if raw.get("direction") is not None:
        out["direction"] = str(raw["direction"])
    if raw.get("status") is not None:
        out["status"] = str(raw["status"])
    if raw.get("recipe"):
        out["recipe"] = str(raw["recipe"])
    if isinstance(raw.get("inventories"), Mapping):
        out["inventories"] = {
            str(slot): {str(k): int(v) for k, v in items.items() if int(v) > 0}
            for slot, items in raw["inventories"].items()
            if isinstance(items, Mapping)
        }
    return out


def _merge_resource_map(
    res_map: dict[tuple[str, int, int], dict[str, Any]],
    entries: Sequence[Mapping[str, Any]],
) -> None:
    for r in entries:
        if not isinstance(r, Mapping):
            continue
        norm = _normalize_resource_entry(r)
        if norm is None:
            continue
        c = norm["center"]
        key = (norm["name"], int(round(c["x"] / 24.0)), int(round(c["y"] / 24.0)))
        prev = res_map.get(key)
        if prev is None or (norm.get("total_amount", 0) >= prev.get("total_amount", 0)):
            res_map[key] = norm


def _merge_entity_map(
    ent_map: dict[str, dict[str, Any]],
    entries: Sequence[Mapping[str, Any]],
) -> None:
    for e in entries:
        if not isinstance(e, Mapping):
            continue
        norm = _normalize_entity_entry(e)
        if norm is None:
            continue
        key = (
            f"un:{norm['unit_number']}"
            if "unit_number" in norm
            else f"{norm['name']}@{norm['position']['x']},{norm['position']['y']}"
        )
        ent_map[key] = norm


def normalize_trajectory_for_replay(trajectory: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a raw `AgentRunner` trajectory (legacy or Phase 4A) into replay frames.

    Returns a JSON-serializable replay bundle with:
    - `meta`: goal, harness_config, termination_reason, metrics
    - `bounds`: `{min_x, max_x, min_y, max_y}`
    - `frames`: list of frame dicts (frame 0 = initial state, frames 1..N = after each step)
    """
    hcfg = dict(trajectory.get("harness_config") or {})
    metrics = dict(trajectory.get("metrics") or {})
    init_state = dict(trajectory.get("initial_state") or {})
    final_state = dict(trajectory.get("final_state") or {})
    mem_summary = dict(trajectory.get("memory_summary") or {})
    raw_steps = list(trajectory.get("steps") or [])

    # Accumulate known resources & entities across the episode for rich map context.
    resources_by_key: dict[tuple[str, int, int], dict[str, Any]] = {}
    _merge_resource_map(resources_by_key, init_state.get("nearby_resources") or [])
    _merge_resource_map(resources_by_key, final_state.get("nearby_resources") or [])
    _merge_resource_map(resources_by_key, mem_summary.get("known_resources") or [])

    entities_by_key: dict[str, dict[str, Any]] = {}
    _merge_entity_map(entities_by_key, init_state.get("nearby_entities") or [])
    init_delivery = (init_state.get("scenario") or {}).get("delivery_chests") or []
    for c in init_delivery:
        if isinstance(c, Mapping) and _clean_pos(c.get("position")):
            _merge_entity_map(
                entities_by_key,
                [{"unit_number": c.get("unit_number"), "name": "red-chest", "type": "container", "position": c["position"]}],
            )

    init_agent = init_state.get("agent") or {}
    init_pos = _clean_pos(init_agent.get("position")) or {"x": 0.0, "y": 0.0}
    init_inv = {str(k): int(v) for k, v in (init_agent.get("inventory") or {}).items() if int(v) > 0}
    init_tick = int(init_state.get("tick") or metrics.get("initial_tick") or 0)
    init_prod = dict((init_state.get("production_stats") or {}).get("produced") or {})

    trail: list[dict[str, float]] = [dict(init_pos)]
    seen_milestones: set[str] = set()
    milestones: list[str] = []
    running_plan_notes: list[str] = []
    running_produced: dict[str, int] = dict(init_prod)

    frames: list[dict[str, Any]] = [
        {
            "frame_index": 0,
            "step": -1,
            "label": "Initial State",
            "tick": init_tick,
            "tick_delta": 0,
            "agent_position": dict(init_pos),
            "trail": [dict(p) for p in trail],
            "inventory": dict(init_inv),
            "produced": dict(running_produced),
            "entities": [dict(v) for v in entities_by_key.values()],
            "resources": [dict(v) for v in resources_by_key.values()],
            "action": None,
            "action_ok": True,
            "action_reason": None,
            "action_result": None,
            "decision_meta": None,
            "milestones": [],
            "ai_notes": "",
            "ai_coords": {},
            "plan_notes": [],
            "python_runs": [],
            "workspace_tool_trace": [],
            "reasoning_content": "",
        }
    ]

    # Map final known entities for legacy fallback enrichment (direction/status/inventories).
    final_entities_by_un: dict[int, dict[str, Any]] = {}
    for e in list(final_state.get("nearby_entities") or []) + list(mem_summary.get("known_entities") or []):
        if isinstance(e, Mapping) and e.get("unit_number") is not None:
            norm = _normalize_entity_entry(e)
            if norm is not None:
                final_entities_by_un[int(e["unit_number"])] = norm

    for idx, step in enumerate(raw_steps):
        if not isinstance(step, Mapping):
            continue
        step_num = int(step.get("step", idx))
        tick_after = int(step.get("tick_after") or step.get("tick_before") or init_tick)
        tick_delta = int(step.get("tick_delta") or 0)
        act = dict(step.get("action") or {})
        res = dict(step.get("action_result") or {})
        act_ok = bool(res.get("ok")) if "ok" in res else True
        act_reason = res.get("reason")
        dm = dict(step.get("decision_meta") or {}) if isinstance(step.get("decision_meta"), Mapping) else {}
        snap = step.get("snapshot") if isinstance(step.get("snapshot"), Mapping) else None

        pos = _clean_pos(step.get("agent_position"))
        if pos is None and snap is not None:
            pos = _clean_pos(snap.get("agent_position"))
        if pos is None:
            pos = dict(trail[-1])
        if pos != trail[-1]:
            trail.append(dict(pos))

        raw_inv = step.get("inventory")
        if not isinstance(raw_inv, Mapping) and snap is not None:
            raw_inv = snap.get("inventory")
        inv = {str(k): int(v) for k, v in (raw_inv or {}).items() if int(v) > 0}

        if snap is not None:
            if isinstance(snap.get("nearby_resources"), list):
                _merge_resource_map(resources_by_key, snap["nearby_resources"])
            if isinstance(snap.get("nearby_entities"), list):
                # Update known map entities with live observations.
                _merge_entity_map(entities_by_key, snap["nearby_entities"])
            prod_snap = (snap.get("production_stats") or {}).get("produced")
            if isinstance(prod_snap, Mapping):
                running_produced = {str(k): int(v) for k, v in prod_snap.items()}
        else:
            # Legacy trajectory reconstruction from action_result details
            cmd = act.get("cmd")
            details = res.get("details") if isinstance(res.get("details"), Mapping) else {}
            if cmd == "place_entity" and act_ok:
                ent_pos = _clean_pos(details.get("position")) or _clean_pos(act)
                un = details.get("unit_number")
                ename = str(details.get("name") or act.get("item") or "entity")
                if ent_pos is not None:
                    ent_obj: dict[str, Any] = {
                        "name": ename,
                        "position": ent_pos,
                        "direction": str(details.get("direction") or act.get("direction") or "north"),
                    }
                    if un is not None:
                        ent_obj["unit_number"] = int(un)
                    _merge_entity_map(entities_by_key, [ent_obj])
                mkey = f"placed:{ename}"
                if mkey not in seen_milestones:
                    seen_milestones.add(mkey)
                    milestones.append(f"tick {tick_after}: placed {ename}")
            elif cmd == "mine_entity" and act_ok and act.get("unit_number") is not None:
                entities_by_key.pop(f"un:{int(act['unit_number'])}", None)
            elif cmd == "mine_nearest" and act_ok:
                item = str(details.get("item") or act.get("resource_name") or "")
                gained = int(details.get("gained") or 0)
                if item and gained > 0:
                    running_produced[item] = running_produced.get(item, 0) + gained
            elif cmd == "craft" and act_ok:
                recipe = str(act.get("recipe") or "")
                cnt = int(act.get("count") or 1)
                if recipe:
                    running_produced[recipe] = running_produced.get(recipe, 0) + cnt
            elif cmd == "take_item" and act_ok:
                item = str(act.get("item") or "")
                cnt = int(details.get("taken") or act.get("count") or 0)
                if item and cnt > 0 and item not in running_produced:
                    running_produced[item] = cnt

            # Track inventory-based milestones for legacy runs
            for item_name, qty in inv.items():
                if qty > 0:
                    mkey = f"have:{item_name}"
                    if mkey not in seen_milestones:
                        seen_milestones.add(mkey)
                        if item_name in {
                            "iron-plate",
                            "copper-plate",
                            "stone-furnace",
                            "burner-mining-drill",
                            "automation-science-pack",
                        }:
                            milestones.append(f"tick {tick_after}: obtained {item_name}")

            # On final step of legacy trajectory, refresh entity details from final_state
            if idx == len(raw_steps) - 1:
                for un, fe in final_entities_by_un.items():
                    entities_by_key[f"un:{un}"] = fe
                final_prod = (final_state.get("production_stats") or {}).get("produced")
                if isinstance(final_prod, Mapping):
                    running_produced = {str(k): int(v) for k, v in final_prod.items()}

        # Plan notes / AI notes / AI coords / Python runs / Reasoning
        step_plan_note = dm.get("plan_note")
        if isinstance(step_plan_note, str) and step_plan_note.strip():
            running_plan_notes.append(step_plan_note.strip())
            if len(running_plan_notes) > 12:
                running_plan_notes = running_plan_notes[-12:]

        ai_notes = ""
        ai_coords: dict[str, Any] = {}
        python_runs: list[dict[str, Any]] = []
        tool_trace: list[dict[str, Any]] = []
        reasoning_text = ""
        frame_milestones = list(milestones)

        if snap is not None:
            if isinstance(snap.get("ai_notes"), str):
                ai_notes = snap["ai_notes"]
            if isinstance(snap.get("ai_coords"), Mapping):
                ai_coords = {str(k): dict(v) for k, v in snap["ai_coords"].items() if isinstance(v, Mapping)}
            if isinstance(snap.get("python_runs"), list):
                python_runs = [dict(r) for r in snap["python_runs"] if isinstance(r, Mapping)]
            if isinstance(snap.get("workspace_tool_trace"), list):
                tool_trace = [dict(t) for t in snap["workspace_tool_trace"] if isinstance(t, Mapping)]
            if isinstance(snap.get("reasoning_content"), str):
                reasoning_text = snap["reasoning_content"]
            if isinstance(snap.get("milestones"), list):
                frame_milestones = [str(m) for m in snap["milestones"]]
        else:
            if isinstance(dm.get("reasoning_content"), str):
                reasoning_text = dm["reasoning_content"]
            if isinstance(dm.get("python_runs"), list):
                python_runs = [dict(r) for r in dm["python_runs"] if isinstance(r, Mapping)]
            if isinstance(dm.get("workspace_tool_trace"), list):
                tool_trace = [dict(t) for t in dm["workspace_tool_trace"] if isinstance(t, Mapping)]

        frames.append(
            {
                "frame_index": idx + 1,
                "step": step_num,
                "label": f"Step {step_num}",
                "tick": tick_after,
                "tick_delta": tick_delta,
                "agent_position": dict(pos),
                "trail": [dict(p) for p in trail],
                "inventory": inv,
                "produced": dict(running_produced),
                "entities": [dict(v) for v in entities_by_key.values()],
                "resources": [dict(v) for v in resources_by_key.values()],
                "action": act,
                "action_ok": act_ok,
                "action_reason": str(act_reason) if act_reason is not None else None,
                "action_result": res,
                "decision_meta": dm if dm else None,
                "milestones": frame_milestones,
                "ai_notes": ai_notes,
                "ai_coords": ai_coords,
                "plan_notes": list(running_plan_notes),
                "python_runs": python_runs,
                "workspace_tool_trace": tool_trace,
                "reasoning_content": reasoning_text,
            }
        )

    # Back-propagate discovered resource clusters into earlier frames so map context stays consistent
    all_resources = [dict(v) for v in resources_by_key.values()]
    for fr in frames:
        if not fr["resources"] and all_resources:
            fr["resources"] = list(all_resources)

    # Compute world bounding box
    xs: list[float] = []
    ys: list[float] = []
    for fr in frames:
        ap = fr["agent_position"]
        xs.append(float(ap["x"]))
        ys.append(float(ap["y"]))
        for e in fr["entities"]:
            p = e["position"]
            xs.append(float(p["x"]))
            ys.append(float(p["y"]))
        for r in fr["resources"]:
            for pt_key in ("nearest", "center"):
                p = r.get(pt_key)
                if p:
                    xs.append(float(p["x"]))
                    ys.append(float(p["y"]))
        for c in (fr.get("ai_coords") or {}).values():
            p = _clean_pos(c)
            if p:
                xs.append(float(p["x"]))
                ys.append(float(p["y"]))

    if not xs:
        xs, ys = [-20.0, 20.0], [-20.0, 20.0]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 24.0)
    pad = max(8.0, span * 0.12)

    return {
        "schema_version": "factorio_replay_v1",
        "meta": {
            "goal": hcfg.get("goal") or mem_summary.get("goal") or "",
            "policy": hcfg.get("policy") or "unknown",
            "formatter": hcfg.get("formatter") or "unknown",
            "memory": hcfg.get("memory") or "unknown",
            "environment": hcfg.get("environment") or {},
            "termination_reason": trajectory.get("termination_reason") or "unknown",
            "steps_executed": len(raw_steps),
            "metrics": {
                k: v
                for k, v in metrics.items()
                if k
                in {
                    "steps_executed",
                    "actions_succeeded",
                    "action_success_rate",
                    "elapsed_game_ticks",
                    "episode_seconds",
                    "mean_decision_ms",
                    "systemone_calls",
                    "chat_calls",
                    "system1_accepts",
                    "system2_fallbacks",
                    "total_input_tokens",
                    "total_output_tokens",
                }
            },
        },
        "bounds": {
            "min_x": round(min_x - pad, 2),
            "max_x": round(max_x + pad, 2),
            "min_y": round(min_y - pad, 2),
            "max_y": round(max_y + pad, 2),
        },
        "frames": frames,
    }


# ---------------------------------------------------------------------------
# Self-contained HTML5 Canvas interactive replay viewer (no external CDNs)
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
  :root {
    --bg: #0f131a;
    --panel: #161c26;
    --panel2: #1d2533;
    --border: #2a3447;
    --text: #e4ebf7;
    --muted: #8b9bb4;
    --accent: #4fb3ff;
    --ok: #46d185;
    --warn: #f0ad4e;
    --err: #ef6262;
    --purple: #b084f7;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 0;
    background: var(--bg); color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 14px; background: var(--panel); border-bottom: 1px solid var(--border);
    gap: 12px; flex-shrink: 0;
  }
  header .title { font-weight: 700; font-size: 14px; letter-spacing: 0.2px; }
  header .meta { font-size: 12px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  main {
    flex: 1; display: grid; grid-template-columns: minmax(420px, 1.35fr) minmax(360px, 1fr);
    min-height: 0;
  }
  .left-pane {
    display: flex; flex-direction: column; border-right: 1px solid var(--border); min-height: 0;
  }
  .canvas-wrap {
    flex: 1; position: relative; background: #0c1016; overflow: hidden; min-height: 0;
  }
  canvas { width: 100%; height: 100%; display: block; cursor: grab; }
  canvas:active { cursor: grabbing; }
  .legend {
    position: absolute; top: 10px; left: 10px;
    background: rgba(15, 19, 26, 0.85); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 8px; font-size: 11px; color: var(--muted);
    display: flex; flex-wrap: wrap; gap: 8px; pointer-events: none; max-width: 92%;
  }
  .legend-item { display: inline-flex; align-items: center; gap: 4px; }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
  .controls {
    background: var(--panel); border-top: 1px solid var(--border);
    padding: 8px 12px; display: flex; flex-direction: column; gap: 6px; flex-shrink: 0;
  }
  .ctrl-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  button, select {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 5px; padding: 4px 10px; font-size: 12px; cursor: pointer;
  }
  button:hover, select:hover { border-color: var(--accent); }
  button.active { background: #1e3b5c; border-color: var(--accent); color: #fff; }
  input[type="range"] { flex: 1; min-width: 140px; accent-color: var(--accent); }
  .step-counter { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--text); min-width: 155px; text-align: right; }
  .right-pane {
    overflow-y: auto; padding: 10px 12px; display: flex; flex-direction: column; gap: 10px;
    background: var(--bg);
  }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 7px; padding: 9px 11px;
  }
  .card h3 {
    margin: 0 0 6px 0; font-size: 12px; text-transform: uppercase; letter-spacing: 0.6px;
    color: var(--muted); display: flex; align-items: center; justify-content: space-between;
  }
  .badge {
    display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600;
  }
  .badge.s1 { background: rgba(70, 209, 133, 0.16); color: var(--ok); border: 1px solid rgba(70, 209, 133, 0.4); }
  .badge.s2 { background: rgba(240, 173, 78, 0.16); color: var(--warn); border: 1px solid rgba(240, 173, 78, 0.4); }
  .badge.chat { background: rgba(79, 179, 255, 0.16); color: var(--accent); border: 1px solid rgba(79, 179, 255, 0.4); }
  .badge.ok { background: rgba(70, 209, 133, 0.16); color: var(--ok); }
  .badge.fail { background: rgba(239, 98, 98, 0.18); color: var(--err); }
  .mono {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11.5px; line-height: 1.45; white-space: pre-wrap; word-break: break-word;
  }
  .code-box {
    background: #0c1016; border: 1px solid var(--border); border-radius: 5px;
    padding: 6px 8px; max-height: 170px; overflow: auto;
  }
  .pills { display: flex; flex-wrap: wrap; gap: 5px; }
  .pill {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 4px;
    padding: 2px 6px; font-size: 11.5px; font-family: ui-monospace, monospace;
  }
  .bar-row { display: flex; align-items: center; gap: 8px; margin: 4px 0; font-size: 11.5px; }
  .bar-label { width: 110px; color: var(--muted); }
  .bar-track { flex: 1; height: 8px; background: #0c1016; border-radius: 4px; overflow: hidden; border: 1px solid var(--border); }
  .bar-fill { height: 100%; background: var(--accent); transition: width 0.12s; }
  .bar-fill.warn { background: var(--warn); }
  .bar-fill.err { background: var(--err); }
  .bar-fill.ok { background: var(--ok); }
  .muted { color: var(--muted); font-size: 11.5px; }
  .kv-grid { display: grid; grid-template-columns: auto 1fr; gap: 3px 10px; font-size: 12px; }
  .kv-k { color: var(--muted); }
  details summary { cursor: pointer; color: var(--accent); font-size: 11.5px; margin-top: 4px; }
</style>
</head>
<body>
<header>
  <div>
    <div class="title" id="hdr-title">Factorio 2D Headless Replay</div>
    <div class="meta" id="hdr-goal"></div>
  </div>
  <div class="meta" id="hdr-stats"></div>
</header>
<main>
  <section class="left-pane">
    <div class="canvas-wrap">
      <canvas id="mapCanvas"></canvas>
      <div class="legend">
        <span class="legend-item"><span class="dot" style="background:#ffd84d"></span>Agent</span>
        <span class="legend-item"><span class="dot" style="background:#6aa3d8"></span>Iron</span>
        <span class="legend-item"><span class="dot" style="background:#e08244"></span>Copper</span>
        <span class="legend-item"><span class="dot" style="background:#545b69"></span>Coal</span>
        <span class="legend-item"><span class="dot" style="background:#c9ba8e"></span>Stone</span>
        <span class="legend-item"><span class="dot" style="background:#f08c3a"></span>Furnace</span>
        <span class="legend-item"><span class="dot" style="background:#56c2d6"></span>Drill</span>
        <span class="legend-item"><span class="dot" style="background:#d9534f"></span>Chest</span>
        <span class="legend-item"><span class="dot" style="background:#38f2ff"></span>AI Coord</span>
      </div>
    </div>
    <div class="controls">
      <div class="ctrl-row">
        <button id="btnFirst" title="First (Home)">|&lt;</button>
        <button id="btnPrev" title="Prev (Left)">&lt;</button>
        <button id="btnPlay" title="Play/Pause (Space)">Play</button>
        <button id="btnNext" title="Next (Right)">&gt;</button>
        <button id="btnLast" title="Last (End)">&gt;|</button>
        <input type="range" id="scrubber" min="0" max="0" value="0" />
        <span class="step-counter" id="stepCounter">Step 0 / 0</span>
      </div>
      <div class="ctrl-row">
        <span class="muted">Speed:</span>
        <select id="speedSel">
          <option value="0.5">0.5x</option>
          <option value="1" selected>1x</option>
          <option value="2">2x</option>
          <option value="4">4x</option>
        </select>
        <button id="btnCamFollow" class="active">Cam: Auto-Follow</button>
        <button id="btnCamFit">Cam: Fit All</button>
        <button id="btnZoomIn">+</button>
        <button id="btnZoomOut">-</button>
        <span class="muted" style="margin-left:auto">Keys: Space / &larr; &rarr; / Drag / Wheel</span>
      </div>
    </div>
  </section>
  <aside class="right-pane">
    <div class="card" id="cardAction">
      <h3><span>Step &amp; Action</span><span id="sourceBadge"></span></h3>
      <div id="actionSummary" class="mono"></div>
      <div id="actionResult" class="muted" style="margin-top:4px;"></div>
    </div>
    <div class="card" id="cardS1">
      <h3><span>Clef-2 System 1 &amp; Escalation</span><span id="phaseBadge" class="muted"></span></h3>
      <div id="s1Body"></div>
    </div>
    <div class="card" id="cardInv">
      <h3><span>Inventory &amp; Production</span><span id="tickInfo" class="muted"></span></h3>
      <div class="muted" style="margin-bottom:4px">Inventory</div>
      <div id="invPills" class="pills"></div>
      <div class="muted" style="margin:6px 0 4px">Produced</div>
      <div id="prodPills" class="pills"></div>
      <div class="muted" style="margin:6px 0 4px">Milestones</div>
      <div id="milestoneList" class="mono muted"></div>
    </div>
    <div class="card" id="cardNotes">
      <h3><span>AI Workspace: Notes &amp; Coords</span><span class="muted" id="coordCount"></span></h3>
      <div id="notesBody" class="code-box mono"></div>
      <div id="coordsBody" class="code-box mono" style="margin-top:6px;"></div>
    </div>
    <div class="card" id="cardPython">
      <h3><span>Python Simulator (run_python)</span><span class="muted" id="pyCount"></span></h3>
      <div id="pyBody" class="mono muted">No Python runs in this step.</div>
    </div>
    <div class="card" id="cardReasoning">
      <h3><span>Qwen4 System 2 Thinking</span><span class="muted" id="thinkInfo"></span></h3>
      <div id="reasoningBody" class="code-box mono muted">No reasoning content for this step.</div>
    </div>
  </aside>
</main>
<script>
const REPLAY_DATA = __REPLAY_JSON__;

const RES_COLORS = {
  "iron-ore": "#6aa3d8",
  "copper-ore": "#e08244",
  "coal": "#545b69",
  "stone": "#c9ba8e",
  "uranium-ore": "#70e05a",
  "crude-oil": "#a45de0",
  "wood": "#5d9e58"
};
const ENT_COLORS = {
  "furnace": "#f08c3a",
  "drill": "#56c2d6",
  "chest": "#d9534f",
  "belt": "#d6b849",
  "inserter": "#e6ca52",
  "assembler": "#6699e6",
  "lab": "#9b78f0",
  "power": "#4cc48a",
  "other": "#98a3b8"
};

const frames = REPLAY_DATA.frames || [];
const bounds = REPLAY_DATA.bounds || {min_x:-30, max_x:30, min_y:-30, max_y:30};
const meta = REPLAY_DATA.meta || {};

let currentIdx = 0;
let playing = false;
let speed = 1.0;
let camMode = "follow"; // "follow" | "fit" | "manual"
let camX = 0, camY = 0, zoom = 10.0; // pixels per Factorio tile
let lastTickMs = 0;
let dragging = false, dragStartX = 0, dragStartY = 0, dragCamX = 0, dragCamY = 0;

const canvas = document.getElementById("mapCanvas");
const ctx = canvas.getContext("2d");
const scrubber = document.getElementById("scrubber");
scrubber.max = Math.max(0, frames.length - 1);

document.getElementById("hdr-title").textContent =
  `Factorio Replay — ${meta.policy || "policy"} (${meta.memory || "memory"})`;
document.getElementById("hdr-goal").textContent = `Goal: ${meta.goal || "(none)"}`;
document.getElementById("hdr-stats").textContent =
  `End: ${meta.termination_reason || "-"} | Steps: ${meta.steps_executed || 0} | Ticks: ${(meta.metrics && meta.metrics.elapsed_game_ticks) || 0}`;

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function fitCameraToBounds() {
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(100, rect.width);
  const h = Math.max(100, rect.height);
  const bw = Math.max(10, bounds.max_x - bounds.min_x);
  const bh = Math.max(10, bounds.max_y - bounds.min_y);
  camX = (bounds.min_x + bounds.max_x) / 2;
  camY = (bounds.min_y + bounds.max_y) / 2;
  zoom = Math.max(2.0, Math.min(28.0, Math.min((w * 0.88) / bw, (h * 0.88) / bh)));
}

function updateCameraForFrame(fr) {
  if (camMode === "fit") {
    fitCameraToBounds();
  } else if (camMode === "follow" && fr && fr.agent_position) {
    camX = fr.agent_position.x;
    camY = fr.agent_position.y;
    if (zoom < 3) zoom = 8.0;
  }
}

function worldToScreen(wx, wy, w, h) {
  return [(wx - camX) * zoom + w / 2, (wy - camY) * zoom + h / 2];
}

function dirAngle(dir) {
  const d = String(dir || "north").toLowerCase();
  if (d === "east" || d === "2" || d === "4") return 0;
  if (d === "south" || d === "4" || d === "8") return Math.PI / 2;
  if (d === "west" || d === "6" || d === "12") return Math.PI;
  return -Math.PI / 2; // north
}

function drawMap(fr) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.floor(rect.width));
  const h = Math.max(1, Math.floor(rect.height));
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#10151d";
  ctx.fillRect(0, 0, w, h);

  // Tile grid
  const stepTiles = zoom >= 12 ? 4 : (zoom >= 5 ? 8 : 16);
  const wx0 = camX - w / (2 * zoom);
  const wx1 = camX + w / (2 * zoom);
  const wy0 = camY - h / (2 * zoom);
  const wy1 = camY + h / (2 * zoom);
  ctx.strokeStyle = "rgba(75, 95, 125, 0.18)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let gx = Math.floor(wx0 / stepTiles) * stepTiles; gx <= wx1; gx += stepTiles) {
    const [sx] = worldToScreen(gx, 0, w, h);
    ctx.moveTo(sx, 0); ctx.lineTo(sx, h);
  }
  for (let gy = Math.floor(wy0 / stepTiles) * stepTiles; gy <= wy1; gy += stepTiles) {
    const [, sy] = worldToScreen(0, gy, w, h);
    ctx.moveTo(0, sy); ctx.lineTo(w, sy);
  }
  ctx.stroke();

  // Origin crosshair
  const [ox, oy] = worldToScreen(0, 0, w, h);
  ctx.strokeStyle = "rgba(130, 160, 200, 0.35)";
  ctx.beginPath();
  ctx.moveTo(ox - 8, oy); ctx.lineTo(ox + 8, oy);
  ctx.moveTo(ox, oy - 8); ctx.lineTo(ox, oy + 8);
  ctx.stroke();

  if (!fr) return;

  // Resources
  for (const r of (fr.resources || [])) {
    const c = r.center || r.nearest;
    if (!c) continue;
    const [sx, sy] = worldToScreen(c.x, c.y, w, h);
    const col = RES_COLORS[r.name] || "#8aa0b8";
    const rad = Math.max(8, Math.min(26, (r.total_amount ? Math.log10(r.total_amount + 10) * 3.8 : 10) * (zoom / 8)));
    ctx.fillStyle = col + "33";
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(sx, sy, rad, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    if (r.nearest && (r.nearest.x !== c.x || r.nearest.y !== c.y)) {
      const [nx, ny] = worldToScreen(r.nearest.x, r.nearest.y, w, h);
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(nx, ny, 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.fillStyle = "#dce6f5";
    ctx.font = "11px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText(r.name.replace("-ore", ""), sx, sy - rad - 3);
  }

  // Entities
  for (const e of (fr.entities || [])) {
    const p = e.position;
    if (!p) continue;
    const [sx, sy] = worldToScreen(p.x, p.y, w, h);
    const col = ENT_COLORS[e.kind] || "#98a3b8";
    const sz = Math.max(10, Math.min(24, zoom * 1.8));
    ctx.save();
    ctx.translate(sx, sy);
    ctx.fillStyle = col + "cc";
    ctx.strokeStyle = (e.status === "working") ? "#ffe169" : "#0b0e14";
    ctx.lineWidth = (e.status === "working") ? 2.2 : 1.4;

    if (e.kind === "furnace") {
      ctx.fillRect(-sz/2, -sz/2, sz, sz);
      ctx.strokeRect(-sz/2, -sz/2, sz, sz);
      if (e.status === "working") {
        ctx.fillStyle = "#ffdf6b";
        ctx.beginPath(); ctx.arc(0, 0, sz * 0.22, 0, Math.PI * 2); ctx.fill();
      }
    } else if (e.kind === "drill" || e.kind === "belt" || e.kind === "inserter") {
      ctx.fillRect(-sz/2, -sz/2, sz, sz);
      ctx.strokeRect(-sz/2, -sz/2, sz, sz);
      // Direction arrow
      ctx.rotate(dirAngle(e.direction));
      ctx.strokeStyle = "#0b0e14";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(-sz*0.25, 0); ctx.lineTo(sz*0.32, 0);
      ctx.lineTo(sz*0.12, -sz*0.2); ctx.moveTo(sz*0.32, 0); ctx.lineTo(sz*0.12, sz*0.2);
      ctx.stroke();
    } else {
      ctx.fillRect(-sz*0.45, -sz*0.45, sz*0.9, sz*0.9);
      ctx.strokeRect(-sz*0.45, -sz*0.45, sz*0.9, sz*0.9);
    }
    ctx.restore();

    ctx.fillStyle = "#e4ebf7";
    ctx.font = "10.5px ui-monospace, monospace";
    ctx.textAlign = "center";
    const tag = e.name.replace("burner-mining-drill", "drill").replace("stone-furnace", "furnace")
      + (e.unit_number != null ? ` #${e.unit_number}` : "");
    ctx.fillText(tag, sx, sy + sz/2 + 11);
  }

  // AI-recorded coords (coords.json)
  const aiCoords = fr.ai_coords || {};
  for (const [label, c] of Object.entries(aiCoords)) {
    if (!c || c.x == null || c.y == null) continue;
    const [sx, sy] = worldToScreen(c.x, c.y, w, h);
    ctx.save();
    ctx.translate(sx, sy);
    ctx.strokeStyle = "#38f2ff";
    ctx.fillStyle = "rgba(56, 242, 255, 0.22)";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(0, -8); ctx.lineTo(8, 0); ctx.lineTo(0, 8); ctx.lineTo(-8, 0); ctx.closePath();
    ctx.fill(); ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#38f2ff";
    ctx.font = "10.5px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.fillText(`[AI] ${label}`, sx + 10, sy + 3);
  }

  // Movement trail
  const trail = fr.trail || [];
  if (trail.length >= 2) {
    ctx.strokeStyle = "rgba(255, 216, 77, 0.72)";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    trail.forEach((pt, i) => {
      const [sx, sy] = worldToScreen(pt.x, pt.y, w, h);
      if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    });
    ctx.stroke();
  }

  // Agent marker + reach radius
  if (fr.agent_position) {
    const [ax, ay] = worldToScreen(fr.agent_position.x, fr.agent_position.y, w, h);
    ctx.strokeStyle = "rgba(255, 216, 77, 0.22)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.arc(ax, ay, 10 * zoom, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "#ffd84d";
    ctx.strokeStyle = "#10151d";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(ax, ay, 6.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#ffd84d";
    ctx.font = "bold 11px ui-monospace, monospace";
    ctx.textAlign = "left";
    ctx.fillText(`@(${fr.agent_position.x.toFixed(1)}, ${fr.agent_position.y.toFixed(1)})`, ax + 9, ay - 6);
  }

  // HUD footer overlay on canvas
  ctx.fillStyle = "rgba(15, 19, 26, 0.78)";
  ctx.fillRect(8, h - 26, 260, 20);
  ctx.fillStyle = "#9bb0cc";
  ctx.font = "11px ui-monospace, monospace";
  ctx.textAlign = "left";
  ctx.fillText(`Cam (${camX.toFixed(1)}, ${camY.toFixed(1)}) | Zoom ${zoom.toFixed(1)}px/tile`, 14, h - 12);
}

function renderRightPane(fr) {
  if (!fr) return;
  scrubber.value = currentIdx;
  document.getElementById("stepCounter").textContent =
    `${fr.label} (${currentIdx}/${Math.max(0, frames.length - 1)}) | T=${fr.tick}`;

  const dm = fr.decision_meta || {};
  const src = dm.decision_source || (fr.step < 0 ? "init" : "policy");
  const srcBadge = document.getElementById("sourceBadge");
  if (src === "system1") {
    srcBadge.innerHTML = `<span class="badge s1">Clef-2 System 1 (0 tok)</span>`;
  } else if (src === "system2_fallback") {
    srcBadge.innerHTML = `<span class="badge s2">Qwen4 S2 Fallback (${esc(dm.fallback_reason || "escalated")})</span>`;
  } else if (src.startsWith("chat")) {
    srcBadge.innerHTML = `<span class="badge chat">Qwen4 Chat (${esc(src)})</span>`;
  } else {
    srcBadge.innerHTML = `<span class="badge">${esc(src)}</span>`;
  }

  if (fr.action) {
    const statusHtml = fr.action_ok
      ? `<span class="badge ok">OK</span>`
      : `<span class="badge fail">FAIL: ${esc(fr.action_reason || "error")}</span>`;
    document.getElementById("actionSummary").innerHTML =
      `${statusHtml} ${esc(JSON.stringify(fr.action))}`;
    document.getElementById("actionResult").textContent =
      `Tick delta: +${fr.tick_delta} | Result: ${JSON.stringify((fr.action_result && fr.action_result.details) || fr.action_result || {})}`;
  } else {
    document.getElementById("actionSummary").textContent = "Episode initial state";
    document.getElementById("actionResult").textContent = "";
  }

  // System 1 telemetry
  const s1Body = document.getElementById("s1Body");
  const phaseBadge = document.getElementById("phaseBadge");
  phaseBadge.textContent = dm.phase ? `phase: ${dm.phase}` : "";
  if (dm.confidence != null || dm.escalation_gate) {
    const gate = dm.escalation_gate || {};
    const conf = dm.confidence != null ? dm.confidence : (gate.confidence || 0);
    const margin = dm.top1_top2_margin != null ? dm.top1_top2_margin : (gate.top1_top2_margin || 0);
    const stuck = dm.stuck_prob != null ? dm.stuck_prob : (gate.stuck_prob || 0);
    const stuckFlag = dm.stuck_or_looping || gate.is_stuck;
    s1Body.innerHTML = `
      <div class="bar-row"><span class="bar-label">S1 Confidence</span>
        <div class="bar-track"><div class="bar-fill ${conf >= (gate.confidence_threshold||0.55) ? 'ok' : 'warn'}" style="width:${(conf*100).toFixed(1)}%"></div></div>
        <span class="mono">${(conf*100).toFixed(1)}%</span></div>
      <div class="bar-row"><span class="bar-label">Top1-Top2 Margin</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(margin*100).toFixed(1)}%"></div></div>
        <span class="mono">${(margin*100).toFixed(1)}%</span></div>
      <div class="bar-row"><span class="bar-label">Stuck (noul)</span>
        <div class="bar-track"><div class="bar-fill ${stuckFlag ? 'err' : 'ok'}" style="width:${(stuck*100).toFixed(1)}%"></div></div>
        <span class="mono">${(stuck*100).toFixed(1)}% ${stuckFlag ? '(STUCK)' : ''}</span></div>
      <div class="muted">S1 top: ${esc(dm.system1_top_choice || dm.selected_key || "-")} | S1 lat: ${esc(dm.s1_latency_ms ?? "-")}ms | S2 lat: ${esc(dm.s2_latency_ms ?? dm.chat_latency_ms ?? "-")}ms</div>
    `;
  } else {
    s1Body.innerHTML = `<div class="muted">No System 1 telemetry on this step.</div>`;
  }

  // Inventory & Production
  document.getElementById("tickInfo").textContent = `Tick ${fr.tick}`;
  const invEntries = Object.entries(fr.inventory || {});
  document.getElementById("invPills").innerHTML = invEntries.length
    ? invEntries.map(([k, v]) => `<span class="pill">${esc(k)}: <b>${v}</b></span>`).join("")
    : `<span class="muted">(empty)</span>`;
  const prodEntries = Object.entries(fr.produced || {});
  document.getElementById("prodPills").innerHTML = prodEntries.length
    ? prodEntries.map(([k, v]) => `<span class="pill">${esc(k)}: <b>${v}</b></span>`).join("")
    : `<span class="muted">(none)</span>`;
  const ms = fr.milestones || [];
  document.getElementById("milestoneList").textContent = ms.length ? ms.join("\n") : "(none yet)";

  // AI Notes & Coords
  const aiNotes = fr.ai_notes || "";
  const planNotes = fr.plan_notes || [];
  const notesText = aiNotes.trim()
    ? aiNotes
    : (planNotes.length ? "[plan_notes]\n" + planNotes.map((n, i) => `${i+1}. ${n}`).join("\n") : "(empty — AI has not written notes yet)");
  document.getElementById("notesBody").textContent = notesText;
  const aiCoords = fr.ai_coords || {};
  const coordKeys = Object.keys(aiCoords);
  document.getElementById("coordCount").textContent = `${coordKeys.length} AI coords`;
  document.getElementById("coordsBody").textContent = coordKeys.length
    ? JSON.stringify(aiCoords, null, 2)
    : "(no AI-recorded coords.json entries)";

  // Python runs
  const pyRuns = fr.python_runs || [];
  document.getElementById("pyCount").textContent = `${pyRuns.length} run(s)`;
  const pyBody = document.getElementById("pyBody");
  if (!pyRuns.length) {
    pyBody.innerHTML = `<span class="muted">No Python runs in this step.</span>`;
  } else {
    pyBody.innerHTML = pyRuns.map((r, i) => `
      <div style="margin-bottom:8px;">
        <div class="muted">#${i+1} rc=${esc(r.returncode)} (${esc(r.elapsed_ms)}ms)${r.timed_out ? " [TIMEOUT]" : ""}</div>
        <div class="code-box mono">${esc(r.code || "")}</div>
        ${r.stdout ? `<div class="code-box mono" style="margin-top:3px;color:#7ee7a7;">stdout:\n${esc(r.stdout)}</div>` : ""}
        ${r.stderr ? `<div class="code-box mono" style="margin-top:3px;color:#f58b8b;">stderr:\n${esc(r.stderr)}</div>` : ""}
      </div>
    `).join("");
  }

  // Reasoning
  const rText = fr.reasoning_content || "";
  document.getElementById("thinkInfo").textContent = rText ? `${rText.length} chars` : "";
  document.getElementById("reasoningBody").textContent =
    rText || "No reasoning content for this step.";
}

function renderAll() {
  const fr = frames[currentIdx];
  updateCameraForFrame(fr);
  drawMap(fr);
  renderRightPane(fr);
}

function setIndex(idx) {
  currentIdx = Math.max(0, Math.min(frames.length - 1, idx));
  renderAll();
}

function setPlay(state) {
  playing = state;
  document.getElementById("btnPlay").textContent = playing ? "Pause" : "Play";
  document.getElementById("btnPlay").classList.toggle("active", playing);
  lastTickMs = performance.now();
}

function loop(now) {
  if (playing && frames.length > 1) {
    const interval = 800 / speed;
    if (now - lastTickMs >= interval) {
      lastTickMs = now;
      if (currentIdx < frames.length - 1) {
        setIndex(currentIdx + 1);
      } else {
        setPlay(false);
      }
    }
  }
  requestAnimationFrame(loop);
}

document.getElementById("btnFirst").onclick = () => { setPlay(false); setIndex(0); };
document.getElementById("btnPrev").onclick = () => { setPlay(false); setIndex(currentIdx - 1); };
document.getElementById("btnPlay").onclick = () => {
  if (!playing && currentIdx >= frames.length - 1) currentIdx = 0;
  setPlay(!playing);
};
document.getElementById("btnNext").onclick = () => { setPlay(false); setIndex(currentIdx + 1); };
document.getElementById("btnLast").onclick = () => { setPlay(false); setIndex(frames.length - 1); };
scrubber.oninput = (e) => { setPlay(false); setIndex(parseInt(e.target.value, 10) || 0); };
document.getElementById("speedSel").onchange = (e) => { speed = parseFloat(e.target.value) || 1.0; };
document.getElementById("btnCamFollow").onclick = () => {
  camMode = "follow";
  document.getElementById("btnCamFollow").classList.add("active");
  document.getElementById("btnCamFit").classList.remove("active");
  renderAll();
};
document.getElementById("btnCamFit").onclick = () => {
  camMode = "fit";
  document.getElementById("btnCamFit").classList.add("active");
  document.getElementById("btnCamFollow").classList.remove("active");
  renderAll();
};
document.getElementById("btnZoomIn").onclick = () => { zoom = Math.min(40, zoom * 1.25); drawMap(frames[currentIdx]); };
document.getElementById("btnZoomOut").onclick = () => { zoom = Math.max(1.5, zoom / 1.25); drawMap(frames[currentIdx]); };

canvas.addEventListener("mousedown", (e) => {
  dragging = true;
  camMode = "manual";
  document.getElementById("btnCamFollow").classList.remove("active");
  document.getElementById("btnCamFit").classList.remove("active");
  dragStartX = e.clientX; dragStartY = e.clientY;
  dragCamX = camX; dragCamY = camY;
});
window.addEventListener("mousemove", (e) => {
  if (!dragging) return;
  camX = dragCamX - (e.clientX - dragStartX) / zoom;
  camY = dragCamY - (e.clientY - dragStartY) / zoom;
  drawMap(frames[currentIdx]);
});
window.addEventListener("mouseup", () => { dragging = false; });
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  zoom = Math.max(1.5, Math.min(40, zoom * (e.deltaY < 0 ? 1.15 : 0.87)));
  drawMap(frames[currentIdx]);
}, { passive: false });

window.addEventListener("keydown", (e) => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
  if (e.code === "Space") { e.preventDefault(); document.getElementById("btnPlay").click(); }
  else if (e.key === "ArrowLeft") { e.preventDefault(); document.getElementById("btnPrev").click(); }
  else if (e.key === "ArrowRight") { e.preventDefault(); document.getElementById("btnNext").click(); }
  else if (e.key === "Home") { e.preventDefault(); document.getElementById("btnFirst").click(); }
  else if (e.key === "End") { e.preventDefault(); document.getElementById("btnLast").click(); }
});
window.addEventListener("resize", () => drawMap(frames[currentIdx]));

fitCameraToBounds();
renderAll();
requestAnimationFrame(loop);
</script>
</body>
</html>
"""


def render_replay_html(
    trajectory: Mapping[str, Any],
    output_path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """Render a self-contained seekable HTML5 Canvas 2D replay viewer (zero external CDNs)."""
    bundle = normalize_trajectory_for_replay(trajectory)
    page_title = title or f"Factorio 2D Replay — {bundle['meta'].get('policy', 'agent')}"
    # Escape `</` so embedded JSON cannot prematurely close the <script> tag.
    safe_json = json.dumps(bundle, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html_text = _HTML_TEMPLATE.replace("__TITLE__", html.escape(page_title)).replace(
        "__REPLAY_JSON__", safe_json
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_text, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# MP4 Video Renderer (Pillow 2D Canvas + HUD -> ffmpeg H.264 yuv420p)
# ---------------------------------------------------------------------------


def _load_font(size: int) -> Any:
    assert ImageFont is not None
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap_text(text: str, max_chars: int, max_lines: int) -> list[str]:
    lines: list[str] = []
    for raw_line in (text or "").splitlines():
        s = raw_line.rstrip()
        if not s:
            lines.append("")
            continue
        while len(s) > max_chars:
            lines.append(s[:max_chars])
            s = s[max_chars:]
            if len(lines) >= max_lines:
                return lines[:max_lines]
        lines.append(s)
        if len(lines) >= max_lines:
            return lines[:max_lines]
    return lines[:max_lines]


def _render_mp4_frame_image(
    bundle: Mapping[str, Any],
    frame: Mapping[str, Any],
    *,
    agent_pos_override: Mapping[str, float] | None = None,
    width: int = 1280,
    height: int = 720,
    font_title: Any = None,
    font_body: Any = None,
    font_small: Any = None,
) -> Any:
    if Image is None or ImageDraw is None:
        raise RuntimeError("Pillow (PIL) is required to render MP4 replay frames")

    img = Image.new("RGB", (width, height), (15, 19, 26))
    draw = ImageDraw.Draw(img)

    map_w = int(width * 0.62)
    hud_x = map_w + 1
    hud_w = width - hud_x

    # Background & panel divider
    draw.rectangle([0, 0, map_w, height], fill=(16, 21, 29))
    draw.rectangle([hud_x, 0, width, height], fill=(22, 28, 38))
    draw.line([(map_w, 0), (map_w, height)], fill=(42, 52, 71), width=2)

    bounds = bundle["bounds"]
    bw = max(12.0, float(bounds["max_x"]) - float(bounds["min_x"]))
    bh = max(12.0, float(bounds["max_y"]) - float(bounds["min_y"]))
    cx = (float(bounds["min_x"]) + float(bounds["max_x"])) / 2.0
    cy = (float(bounds["min_y"]) + float(bounds["max_y"])) / 2.0
    zoom = min((map_w - 60) / bw, (height - 80) / bh)

    def w2s(wx: float, wy: float) -> tuple[float, float]:
        return ((wx - cx) * zoom + map_w / 2.0, (wy - cy) * zoom + height / 2.0)

    # Grid lines
    grid_step = 8 if zoom >= 6 else 16
    gx = math.floor(float(bounds["min_x"]) / grid_step) * grid_step
    while gx <= float(bounds["max_x"]):
        sx, _ = w2s(gx, cy)
        if 0 <= sx < map_w:
            draw.line([(sx, 0), (sx, height)], fill=(28, 36, 48), width=1)
        gx += grid_step
    gy = math.floor(float(bounds["min_y"]) / grid_step) * grid_step
    while gy <= float(bounds["max_y"]):
        _, sy = w2s(cx, gy)
        if 0 <= sy < height:
            draw.line([(0, sy), (map_w, sy)], fill=(28, 36, 48), width=1)
        gy += grid_step

    # Resources
    for r in frame.get("resources") or []:
        c = r.get("center") or r.get("nearest")
        if not c:
            continue
        sx, sy = w2s(float(c["x"]), float(c["y"]))
        col = _hex_to_rgb(RESOURCE_COLORS_HEX.get(str(r.get("name")), "#8aa0b8"))
        fill_col = (col[0] // 3 + 12, col[1] // 3 + 12, col[2] // 3 + 16)
        rad = max(8.0, min(22.0, zoom * 1.8))
        draw.ellipse([sx - rad, sy - rad, sx + rad, sy + rad], fill=fill_col, outline=col, width=2)
        draw.text((sx - 18, sy - rad - 13), str(r.get("name", "")).replace("-ore", ""), fill=(215, 226, 240), font=font_small)

    # Entities
    for e in frame.get("entities") or []:
        p = e.get("position")
        if not p:
            continue
        sx, sy = w2s(float(p["x"]), float(p["y"]))
        col = _hex_to_rgb(ENTITY_COLORS_HEX.get(str(e.get("kind")), "#98a3b8"))
        sz = max(7.0, min(14.0, zoom * 1.1))
        outline = (255, 225, 105) if e.get("status") == "working" else (11, 14, 20)
        draw.rectangle([sx - sz, sy - sz, sx + sz, sy + sz], fill=col, outline=outline, width=2)
        if e.get("kind") == "furnace" and e.get("status") == "working":
            draw.ellipse([sx - 3, sy - 3, sx + 3, sy + 3], fill=(255, 223, 107))
        elif e.get("kind") in {"drill", "belt", "inserter"}:
            d = str(e.get("direction") or "north").lower()
            dx_a, dy_a = {"east": (1, 0), "south": (0, 1), "west": (-1, 0)}.get(d, (0, -1))
            ax0, ay0 = sx - dx_a * sz * 0.45, sy - dy_a * sz * 0.45
            ax1, ay1 = sx + dx_a * sz * 0.55, sy + dy_a * sz * 0.55
            draw.line([(ax0, ay0), (ax1, ay1)], fill=(11, 14, 20), width=2)
            draw.ellipse([ax1 - 2, ay1 - 2, ax1 + 2, ay1 + 2], fill=(255, 235, 130))
        tag = str(e.get("name", "")).replace("burner-mining-drill", "drill").replace("stone-furnace", "furnace")
        if e.get("unit_number") is not None:
            tag += f" #{e['unit_number']}"
        draw.text((sx - 20, sy + sz + 2), tag, fill=(230, 236, 246), font=font_small)

    # AI-recorded coords
    for label, c in (frame.get("ai_coords") or {}).items():
        if not isinstance(c, Mapping) or "x" not in c or "y" not in c:
            continue
        sx, sy = w2s(float(c["x"]), float(c["y"]))
        pts = [(sx, sy - 7), (sx + 7, sy), (sx, sy + 7), (sx - 7, sy)]
        draw.polygon(pts, fill=(30, 95, 110), outline=(56, 242, 255))
        draw.text((sx + 9, sy - 6), f"[AI]{label}", fill=(56, 242, 255), font=font_small)

    # Trail
    trail = list(frame.get("trail") or [])
    ap = dict(agent_pos_override or frame.get("agent_position") or {"x": 0.0, "y": 0.0})
    if len(trail) >= 2:
        pts = [w2s(float(pt["x"]), float(pt["y"])) for pt in trail]
        draw.line(pts, fill=(255, 216, 77), width=2)
    ax, ay = w2s(float(ap["x"]), float(ap["y"]))
    draw.ellipse([ax - 7, ay - 7, ax + 7, ay + 7], fill=(255, 216, 77), outline=(16, 21, 29), width=2)
    draw.text((ax + 9, ay - 12), f"@({float(ap['x']):.1f},{float(ap['y']):.1f})", fill=(255, 226, 120), font=font_small)

    # Map title bar
    meta = bundle["meta"]
    draw.rectangle([0, 0, map_w, 30], fill=(15, 19, 26))
    draw.text(
        (10, 7),
        f"Factorio 2D Replay | {meta.get('policy', '')} | {meta.get('memory', '')}",
        fill=(228, 235, 247),
        font=font_body,
    )

    # Right HUD
    x0 = hud_x + 14
    y = 14
    max_chars = max(32, (hud_w - 28) // 7)

    # Step & Tick header
    total_steps = max(0, len(bundle["frames"]) - 1)
    draw.text(
        (x0, y),
        f"{frame.get('label', 'Step')} / {total_steps}   Tick: {frame.get('tick', 0)} (+{frame.get('tick_delta', 0)})",
        fill=(255, 255, 255),
        font=font_title,
    )
    y += 26

    # S1/S2 Badge
    dm = frame.get("decision_meta") or {}
    src = dm.get("decision_source") or ("init" if frame.get("step", -1) < 0 else "policy")
    if src == "system1":
        badge_col = (70, 209, 133)
        badge_txt = f"S1 Clef-2 ACCEPT (conf={dm.get('confidence', 0):.2f}, stuck={dm.get('stuck_prob', 0):.2f})"
    elif src == "system2_fallback":
        badge_col = (240, 173, 78)
        badge_txt = f"S2 Qwen4 FALLBACK ({dm.get('fallback_reason', 'escalated')})"
    else:
        badge_col = (79, 179, 255)
        badge_txt = f"Source: {src}"
    draw.rectangle([x0, y, width - 14, y + 22], fill=(29, 37, 51), outline=badge_col, width=1)
    draw.text((x0 + 6, y + 4), badge_txt[:max_chars], fill=badge_col, font=font_small)
    y += 30

    # Action
    draw.text((x0, y), "ACTION", fill=(139, 155, 180), font=font_small)
    y += 16
    act = frame.get("action")
    if act:
        ok_col = (70, 209, 133) if frame.get("action_ok", True) else (239, 98, 98)
        ok_str = "OK" if frame.get("action_ok", True) else f"FAIL({frame.get('action_reason', 'err')})"
        act_str = f"[{ok_str}] {json.dumps(act, separators=(',', ':'), ensure_ascii=False)}"
        for line in _wrap_text(act_str, max_chars, 3):
            draw.text((x0, y), line, fill=ok_col, font=font_small)
            y += 15
    else:
        draw.text((x0, y), "(Initial state)", fill=(160, 175, 195), font=font_small)
        y += 16
    y += 8

    # Inventory
    draw.text((x0, y), "INVENTORY", fill=(139, 155, 180), font=font_small)
    y += 16
    inv = frame.get("inventory") or {}
    inv_str = ", ".join(f"{k}:{v}" for k, v in sorted(inv.items())) or "(empty)"
    for line in _wrap_text(inv_str, max_chars, 3):
        draw.text((x0, y), line, fill=(228, 235, 247), font=font_small)
        y += 15
    y += 6

    # Produced
    draw.text((x0, y), "PRODUCED", fill=(139, 155, 180), font=font_small)
    y += 16
    prod = frame.get("produced") or {}
    prod_str = ", ".join(f"{k}:{v}" for k, v in sorted(prod.items())) or "(none)"
    for line in _wrap_text(prod_str, max_chars, 2):
        draw.text((x0, y), line, fill=(170, 212, 255), font=font_small)
        y += 15
    y += 6

    # Milestones
    draw.text((x0, y), "MILESTONES", fill=(139, 155, 180), font=font_small)
    y += 16
    ms = frame.get("milestones") or []
    for line in (ms[-4:] if ms else ["(none)"]):
        draw.text((x0, y), line[:max_chars], fill=(130, 224, 170), font=font_small)
        y += 15
    y += 8

    # AI Notes / Plan Notes excerpt
    draw.text((x0, y), "AI NOTES / COORDS", fill=(139, 155, 180), font=font_small)
    y += 16
    notes_src = (frame.get("ai_notes") or "").strip()
    if not notes_src:
        pn = frame.get("plan_notes") or []
        notes_src = pn[-1] if pn else "(no notes)"
    ai_coords = frame.get("ai_coords") or {}
    if ai_coords:
        coord_summary = "Coords: " + ", ".join(f"{k}({v.get('x')},{v.get('y')})" for k, v in list(ai_coords.items())[:4])
        notes_src = coord_summary + "\n" + notes_src
    for line in _wrap_text(notes_src, max_chars, 5):
        draw.text((x0, y), line, fill=(220, 228, 240), font=font_small)
        y += 15
    y += 8

    # Python simulator excerpt (if present)
    py_runs = frame.get("python_runs") or []
    if py_runs and y < height - 60:
        draw.text((x0, y), f"PYTHON SIMULATOR ({len(py_runs)} run)", fill=(176, 132, 247), font=font_small)
        y += 16
        last_py = py_runs[-1]
        out_txt = (last_py.get("stdout") or last_py.get("stderr") or "(no output)").strip()
        for line in _wrap_text(out_txt, max_chars, 4):
            if y > height - 20:
                break
            draw.text((x0, y), line, fill=(126, 231, 167), font=font_small)
            y += 15

    return img


def render_replay_mp4(
    trajectory: Mapping[str, Any],
    output_path: str | Path,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 10,
    hold_frames: int = 6,
    interp_frames: int = 4,
    ffmpeg_path: str | Path | None = None,
) -> Path:
    """Render a 2D top-down + HUD replay video as H.264 MP4 (`yuv420p`) via `ffmpeg`."""
    if Image is None:
        raise RuntimeError("Pillow (PIL) is required to render MP4 replays")
    if width <= 0 or height <= 0 or (width % 2 != 0) or (height % 2 != 0):
        raise ValueError("MP4 width and height must be positive even integers for yuv420p")
    if fps <= 0 or hold_frames < 1 or interp_frames < 0:
        raise ValueError("Invalid fps / hold_frames / interp_frames")

    ffmpeg_bin, env = find_ffmpeg_binary(ffmpeg_path)
    bundle = normalize_trajectory_for_replay(trajectory)
    frames = bundle["frames"]
    if not frames:
        raise ValueError("Trajectory produced zero replay frames")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    font_title = _load_font(16)
    font_body = _load_font(13)
    font_small = _load_font(11)

    cmd = [
        str(ffmpeg_bin),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-preset",
        "fast",
        "-crf",
        "20",
        str(out),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stdin is not None
    try:
        for i, fr in enumerate(frames):
            # Smoothly interpolate agent movement from previous frame to current frame.
            if i > 0 and interp_frames > 0:
                prev_pos = frames[i - 1]["agent_position"]
                curr_pos = fr["agent_position"]
                dx = float(curr_pos["x"]) - float(prev_pos["x"])
                dy = float(curr_pos["y"]) - float(prev_pos["y"])
                if math.hypot(dx, dy) > 0.25:
                    for k in range(1, interp_frames + 1):
                        t = k / float(interp_frames + 1)
                        interp_pos = {
                            "x": float(prev_pos["x"]) + dx * t,
                            "y": float(prev_pos["y"]) + dy * t,
                        }
                        img = _render_mp4_frame_image(
                            bundle,
                            fr,
                            agent_pos_override=interp_pos,
                            width=width,
                            height=height,
                            font_title=font_title,
                            font_body=font_body,
                            font_small=font_small,
                        )
                        proc.stdin.write(img.tobytes())

            base_img = _render_mp4_frame_image(
                bundle,
                fr,
                width=width,
                height=height,
                font_title=font_title,
                font_body=font_body,
                font_small=font_small,
            )
            raw_bytes = base_img.tobytes()
            reps = hold_frames + (fps if i == len(frames) - 1 else 0)
            for _ in range(reps):
                proc.stdin.write(raw_bytes)
    finally:
        proc.stdin.close()

    stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
    rc = proc.wait(timeout=120)
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}: {stderr_bytes.decode('utf-8', 'replace')}")
    return out


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a Factorio trajectory JSON into a 2D interactive HTML5 Canvas viewer and/or H.264 MP4."
    )
    parser.add_argument("trajectory", help="Input trajectory JSON path.")
    parser.add_argument("--html", dest="html_out", default=None, help="Output self-contained .html replay path.")
    parser.add_argument("--mp4", dest="mp4_out", default=None, help="Output H.264 .mp4 replay path.")
    parser.add_argument("--title", default=None, help="Optional HTML page title.")
    parser.add_argument("--width", type=int, default=1280, help="MP4 video width (even int).")
    parser.add_argument("--height", type=int, default=720, help="MP4 video height (even int).")
    parser.add_argument("--fps", type=int, default=10, help="MP4 frame rate.")
    parser.add_argument("--hold-frames", type=int, default=6, help="Frames to hold per step.")
    parser.add_argument("--interp-frames", type=int, default=4, help="Interpolated movement frames between steps.")
    parser.add_argument("--ffmpeg", default=None, help="Optional explicit ffmpeg binary path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.html_out and not args.mp4_out:
        print("Error: specify at least one of --html or --mp4", file=sys.stderr)
        return 2
    traj_path = Path(args.trajectory)
    trajectory = json.loads(traj_path.read_text(encoding="utf-8"))
    if args.html_out:
        out_html = render_replay_html(trajectory, args.html_out, title=args.title)
        print(f"Wrote HTML replay: {out_html}")
    if args.mp4_out:
        out_mp4 = render_replay_mp4(
            trajectory,
            args.mp4_out,
            width=args.width,
            height=args.height,
            fps=args.fps,
            hold_frames=args.hold_frames,
            interp_frames=args.interp_frames,
            ffmpeg_path=args.ffmpeg,
        )
        print(f"Wrote MP4 replay: {out_mp4}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
