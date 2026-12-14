"""Vanilla Factorio 2.1 recipe, smelting, fuel, and 2D footprint constants for AI Python simulations.

Exposed inside the `AIWorkspace.run_python` sandbox so System 2 (`Qwen4`) can compute
exact material requirements, smelting times, fuel budgets, and 2D entity layout checks.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

# Raw starter resources (vanilla Factorio 2.1)
RAW_RESOURCES: dict[str, dict[str, Any]] = {
    "iron-ore": {"mining_time_s": 1.0, "smelts_to": "iron-plate"},
    "copper-ore": {"mining_time_s": 1.0, "smelts_to": "copper-plate"},
    "coal": {"mining_time_s": 1.0, "fuel_mj": 4.0},
    "stone": {"mining_time_s": 1.0, "smelts_to": "stone-brick"},
    "wood": {"mining_time_s": 0.5, "fuel_mj": 2.0},
}

# Cardinal direction unit vectors in Factorio coordinates (+x east, +y south)
DIRECTION_VECTORS: dict[str, tuple[int, int]] = {
    "north": (0, -1),
    "east": (1, 0),
    "south": (0, 1),
    "west": (-1, 0),
}

# Vanilla Factorio 2.1 `vector_to_place_result` when facing north (rotated CW 90 deg per step)
DRILL_DROP_VECTORS_NORTH: dict[str, tuple[float, float]] = {
    "burner-mining-drill": (-0.35, -1.3),
    "electric-mining-drill": (0.0, -1.85),
}

# Crafting recipes: recipe_name -> {"ingredients": {item: qty}, "output": qty, "time_s": float}
RECIPES: dict[str, dict[str, Any]] = {
    "stone-furnace": {"ingredients": {"stone": 5}, "output": 1, "time_s": 0.5},
    "steel-furnace": {"ingredients": {"steel-plate": 6, "stone-brick": 10}, "output": 1, "time_s": 3.0},
    "wooden-chest": {"ingredients": {"wood": 2}, "output": 1, "time_s": 0.5},
    "iron-chest": {"ingredients": {"iron-plate": 8}, "output": 1, "time_s": 0.5},
    "iron-gear-wheel": {"ingredients": {"iron-plate": 2}, "output": 1, "time_s": 0.5},
    "iron-stick": {"ingredients": {"iron-plate": 1}, "output": 2, "time_s": 0.5},
    "copper-cable": {"ingredients": {"copper-plate": 1}, "output": 2, "time_s": 0.5},
    "electronic-circuit": {"ingredients": {"iron-plate": 1, "copper-cable": 3}, "output": 1, "time_s": 0.5},
    "burner-mining-drill": {
        "ingredients": {"iron-gear-wheel": 3, "stone-furnace": 1, "iron-plate": 3},
        "output": 1,
        "time_s": 2.0,
    },
    "electric-mining-drill": {
        "ingredients": {"electronic-circuit": 3, "iron-gear-wheel": 5, "iron-plate": 10},
        "output": 1,
        "time_s": 2.0,
    },
    "burner-inserter": {"ingredients": {"iron-plate": 1, "iron-gear-wheel": 1}, "output": 1, "time_s": 0.5},
    "inserter": {
        "ingredients": {"electronic-circuit": 1, "iron-gear-wheel": 1, "iron-plate": 1},
        "output": 1,
        "time_s": 0.5,
    },
    "long-handed-inserter": {
        "ingredients": {"iron-gear-wheel": 1, "iron-plate": 1, "inserter": 1},
        "output": 1,
        "time_s": 0.5,
    },
    "transport-belt": {"ingredients": {"iron-plate": 1, "iron-gear-wheel": 1}, "output": 2, "time_s": 0.5},
    "underground-belt": {"ingredients": {"iron-plate": 10, "transport-belt": 5}, "output": 2, "time_s": 1.0},
    "splitter": {
        "ingredients": {"electronic-circuit": 5, "iron-plate": 5, "transport-belt": 4},
        "output": 1,
        "time_s": 1.0,
    },
    "pipe": {"ingredients": {"iron-plate": 1}, "output": 1, "time_s": 0.5},
    "pipe-to-ground": {"ingredients": {"pipe": 10, "iron-plate": 5}, "output": 2, "time_s": 0.5},
    "small-electric-pole": {"ingredients": {"wood": 1, "copper-cable": 2}, "output": 2, "time_s": 0.5},
    "offshore-pump": {"ingredients": {"iron-gear-wheel": 2, "pipe": 3}, "output": 1, "time_s": 0.5},
    "boiler": {"ingredients": {"stone-furnace": 1, "pipe": 4}, "output": 1, "time_s": 0.5},
    "steam-engine": {"ingredients": {"iron-gear-wheel": 8, "pipe": 5, "iron-plate": 10}, "output": 1, "time_s": 0.5},
    "assembling-machine-1": {
        "ingredients": {"electronic-circuit": 3, "iron-gear-wheel": 5, "iron-plate": 9},
        "output": 1,
        "time_s": 0.5,
    },
    "automation-science-pack": {"ingredients": {"copper-plate": 1, "iron-gear-wheel": 1}, "output": 1, "time_s": 5.0},
    "logistic-science-pack": {"ingredients": {"inserter": 1, "transport-belt": 1}, "output": 1, "time_s": 6.0},
    "lab": {
        "ingredients": {"electronic-circuit": 10, "iron-gear-wheel": 10, "transport-belt": 4},
        "output": 1,
        "time_s": 2.0,
    },
    "stone-wall": {"ingredients": {"stone-brick": 5}, "output": 1, "time_s": 0.5},
}

# Smelting recipes: product -> {"input": item, "input_qty": int, "output": int, "time_s": float}
SMELTING: dict[str, dict[str, Any]] = {
    "iron-plate": {"input": "iron-ore", "input_qty": 1, "output": 1, "time_s": 3.2},
    "copper-plate": {"input": "copper-ore", "input_qty": 1, "output": 1, "time_s": 3.2},
    "stone-brick": {"input": "stone", "input_qty": 2, "output": 1, "time_s": 3.2},
    "steel-plate": {"input": "iron-plate", "input_qty": 5, "output": 1, "time_s": 16.0},
}

# Fuel energy in megajoules (MJ)
FUEL_ENERGY_MJ: dict[str, float] = {
    "wood": 2.0,
    "coal": 4.0,
    "solid-fuel": 12.0,
    "rocket-fuel": 100.0,
    "nuclear-fuel": 1210.0,
}

# Entity 2D tile footprints (width, height) and key rates (vanilla Factorio 2.1)
ENTITIES: dict[str, dict[str, Any]] = {
    "stone-furnace": {"size": (2, 2), "crafting_speed": 1.0, "energy_kw": 90.0},
    "steel-furnace": {"size": (2, 2), "crafting_speed": 2.0, "energy_kw": 90.0},
    "electric-furnace": {"size": (3, 3), "crafting_speed": 2.0, "energy_kw": 180.0},
    "burner-mining-drill": {"size": (2, 2), "mining_speed": 0.25, "energy_kw": 150.0},
    "electric-mining-drill": {"size": (3, 3), "mining_speed": 0.5, "energy_kw": 90.0},
    "wooden-chest": {"size": (1, 1)},
    "iron-chest": {"size": (1, 1)},
    "steel-chest": {"size": (1, 1)},
    "transport-belt": {"size": (1, 1), "items_per_s": 15.0},
    "burner-inserter": {"size": (1, 1), "energy_kw": 94.2, "pickup_reach": 1.0, "drop_reach": 1.2},
    "inserter": {"size": (1, 1), "energy_kw": 13.0, "pickup_reach": 1.0, "drop_reach": 1.2},
    "long-handed-inserter": {"size": (1, 1), "energy_kw": 18.0, "pickup_reach": 2.0, "drop_reach": 2.2},
    "assembling-machine-1": {"size": (3, 3), "crafting_speed": 0.5, "energy_kw": 75.0},
    "boiler": {"size": (3, 2), "energy_kw": 1800.0},
    "steam-engine": {"size": (3, 5), "max_output_kw": 900.0},
    "offshore-pump": {"size": (1, 1), "pumping_speed": 1200.0},
    "pipe": {"size": (1, 1)},
    "small-electric-pole": {"size": (1, 1), "supply_radius": 2.5, "wire_reach": 7.5},
    "medium-electric-pole": {"size": (1, 1), "supply_radius": 3.5, "wire_reach": 9.0},
    "lab": {"size": (3, 3), "energy_kw": 60.0},
}

# Factorio 2.1.25 vanilla trigger technologies (non-cheating tech-screen facts).
TRIGGER_TECHNOLOGIES: dict[str, dict[str, Any]] = {
    "steam-power": {
        "prerequisites": [],
        "research_trigger": {"type": "craft-item", "item": "iron-plate", "count": 50},
        "unlocks_recipes": ["pipe", "pipe-to-ground", "offshore-pump", "boiler", "steam-engine"],
    },
    "electronics": {
        "prerequisites": [],
        "research_trigger": {"type": "craft-item", "item": "copper-plate", "count": 10},
        "unlocks_recipes": ["copper-cable", "electronic-circuit", "lab", "inserter", "small-electric-pole"],
    },
    "automation-science-pack": {
        "prerequisites": ["steam-power", "electronics"],
        "research_trigger": {"type": "craft-item", "item": "lab", "count": 1},
        "unlocks_recipes": ["automation-science-pack"],
    },
}

# Early science-pack technologies unlocked after `automation-science-pack`.
SCIENCE_TECHNOLOGIES: dict[str, dict[str, Any]] = {
    "automation": {
        "prerequisites": ["automation-science-pack"],
        "unit": {"count": 10, "time_s": 10.0, "ingredients": {"automation-science-pack": 1}},
        "unlocks_recipes": ["assembling-machine-1", "long-handed-inserter"],
    },
    "logistics": {
        "prerequisites": ["automation-science-pack"],
        "unit": {"count": 20, "time_s": 15.0, "ingredients": {"automation-science-pack": 1}},
        "unlocks_recipes": ["underground-belt", "splitter"],
    },
    "electric-mining-drill": {
        "prerequisites": ["automation-science-pack"],
        "unit": {"count": 25, "time_s": 10.0, "ingredients": {"automation-science-pack": 1}},
        "unlocks_recipes": ["electric-mining-drill"],
    },
    "steel-processing": {
        "prerequisites": ["automation-science-pack"],
        "unit": {"count": 50, "time_s": 5.0, "ingredients": {"automation-science-pack": 1}},
        "unlocks_recipes": ["steel-plate", "steel-chest"],
    },
    "fast-inserter": {
        "prerequisites": ["automation-science-pack"],
        "unit": {"count": 30, "time_s": 15.0, "ingredients": {"automation-science-pack": 1}},
        "unlocks_recipes": ["fast-inserter"],
    },
    "logistic-science-pack": {
        "prerequisites": ["automation-science-pack"],
        "unit": {"count": 75, "time_s": 5.0, "ingredients": {"automation-science-pack": 1}},
        "unlocks_recipes": ["logistic-science-pack"],
    },
    "landfill": {
        "prerequisites": ["logistic-science-pack"],
        "unit": {
            "count": 50,
            "time_s": 30.0,
            "ingredients": {"automation-science-pack": 1, "logistic-science-pack": 1},
        },
        "unlocks_recipes": ["landfill"],
    },
    "circuit-network": {
        "prerequisites": ["logistic-science-pack"],
        "unit": {
            "count": 100,
            "time_s": 15.0,
            "ingredients": {"automation-science-pack": 1, "logistic-science-pack": 1},
        },
        "unlocks_recipes": [],
    },
    "toolbelt": {
        "prerequisites": ["logistic-science-pack"],
        "unit": {
            "count": 100,
            "time_s": 30.0,
            "ingredients": {"automation-science-pack": 1, "logistic-science-pack": 1},
        },
        "unlocks_recipes": [],
    },
    "automation-2": {
        "prerequisites": ["automation", "logistic-science-pack", "steel-processing"],
        "unit": {
            "count": 40,
            "time_s": 15.0,
            "ingredients": {"automation-science-pack": 1, "logistic-science-pack": 1},
        },
        "unlocks_recipes": ["assembling-machine-2"],
    },
    "logistics-2": {
        "prerequisites": ["logistic-science-pack", "logistics"],
        "unit": {
            "count": 200,
            "time_s": 30.0,
            "ingredients": {"automation-science-pack": 1, "logistic-science-pack": 1},
        },
        "unlocks_recipes": ["fast-transport-belt", "fast-underground-belt", "fast-splitter"],
    },
}

TICKS_PER_SECOND: int = 60


def total_raw_materials(
    item: str,
    count: int = 1,
    *,
    expand_smelting: bool = True,
    inventory: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Compute total raw resource requirements to produce `count` of `item`."""
    inv = {str(k): int(v) for k, v in (inventory or {}).items() if int(v) > 0}
    raw: dict[str, int] = {}

    def need(name: str, qty: int) -> None:
        if qty <= 0:
            return
        have = inv.get(name, 0)
        if have > 0:
            used = min(have, qty)
            inv[name] = have - used
            qty -= used
            if qty <= 0:
                return
        if name in RECIPES:
            spec = RECIPES[name]
            out_q = int(spec["output"])
            crafts = math.ceil(qty / out_q)
            surplus = crafts * out_q - qty
            if surplus > 0:
                inv[name] = inv.get(name, 0) + surplus
            for ing, per in spec["ingredients"].items():
                need(ing, per * crafts)
        elif expand_smelting and name in SMELTING:
            sm = SMELTING[name]
            out_q = int(sm["output"])
            batches = math.ceil(qty / out_q)
            surplus = batches * out_q - qty
            if surplus > 0:
                inv[name] = inv.get(name, 0) + surplus
            need(sm["input"], int(sm["input_qty"]) * batches)
        else:
            raw[name] = raw.get(name, 0) + qty

    need(item, int(count))
    return dict(sorted(raw.items()))


def smelting_plan(
    product: str,
    count: int,
    *,
    furnace: str = "stone-furnace",
    furnace_count: int = 1,
    fuel: str = "coal",
) -> dict[str, Any]:
    """Calculate smelting duration (seconds & ticks), input ore, and fuel items required."""
    if product not in SMELTING:
        raise ValueError(f"Unknown smelting product: {product!r}")
    if furnace not in ENTITIES or "crafting_speed" not in ENTITIES[furnace]:
        raise ValueError(f"Unknown furnace: {furnace!r}")
    if fuel not in FUEL_ENERGY_MJ:
        raise ValueError(f"Unknown fuel: {fuel!r}")
    if count <= 0 or furnace_count <= 0:
        raise ValueError("count and furnace_count must be positive")

    sm = SMELTING[product]
    f_spec = ENTITIES[furnace]
    batches = math.ceil(count / int(sm["output"]))
    total_furnace_s = batches * float(sm["time_s"]) / float(f_spec["crafting_speed"])
    wall_s = total_furnace_s / float(furnace_count)
    energy_mj = (float(f_spec["energy_kw"]) / 1000.0) * total_furnace_s
    fuel_items = math.ceil(energy_mj / FUEL_ENERGY_MJ[fuel])
    return {
        "product": product,
        "count": int(count),
        "input_item": sm["input"],
        "input_qty": batches * int(sm["input_qty"]),
        "furnace": furnace,
        "furnace_count": int(furnace_count),
        "wall_seconds": round(wall_s, 2),
        "wall_ticks": int(math.ceil(wall_s * TICKS_PER_SECOND)),
        "energy_mj": round(energy_mj, 3),
        "fuel": fuel,
        "fuel_items_needed": int(fuel_items),
    }


def check_grid_overlap(
    placements: Sequence[Mapping[str, Any]],
) -> list[tuple[int, int]]:
    """Return index pairs `(i, j)` of 2D placements whose bounding boxes overlap.

    Each placement dict expects `{"name": str, "x": float, "y": float}` (or explicit `w`, `h`).
    """
    boxes: list[tuple[float, float, float, float]] = []
    for p in placements:
        name = str(p.get("name", ""))
        default_w, default_h = ENTITIES.get(name, {}).get("size", (1, 1))
        if "w" not in p and "h" not in p and p.get("direction") is not None:
            try:
                ndir = _normalize_cardinal_direction(p["direction"])
                if ndir in ("east", "west"):
                    default_w, default_h = default_h, default_w
            except ValueError:
                pass
        w = float(p.get("w", default_w))
        h = float(p.get("h", default_h))
        cx, cy = float(p["x"]), float(p["y"])
        boxes.append((cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0))

    overlaps: list[tuple[int, int]] = []
    for i in range(len(boxes)):
        ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            bx0, by0, bx1, by1 = boxes[j]
            if ax0 < bx1 - 1e-6 and ax1 > bx0 + 1e-6 and ay0 < by1 - 1e-6 and ay1 > by0 + 1e-6:
                overlaps.append((i, j))
    return overlaps


def _normalize_cardinal_direction(direction: Any) -> str:
    """Normalize Factorio 2.1 direction string or numeric ID (0=N, 4=E, 8=S, 12=W)."""
    if isinstance(direction, str):
        d = direction.strip().lower()
        if d in DIRECTION_VECTORS:
            return d
        if d in {"0"}:
            return "north"
        if d in {"2", "4"}:
            return "east"
        if d in {"8"}:
            return "south"
        if d in {"6", "12"}:
            return "west"
    elif isinstance(direction, int) and not isinstance(direction, bool):
        id_map = {0: "north", 4: "east", 8: "south", 12: "west"}
        if direction in id_map:
            return id_map[direction]
    raise ValueError(f"Unsupported cardinal direction: {direction!r}")


def _rotate_cw(vx: float, vy: float, direction: str) -> tuple[float, float]:
    """Rotate north-oriented offset `(vx, vy)` into Factorio cardinal direction."""
    if direction == "north":
        return (vx, vy)
    if direction == "east":
        return (-vy, vx)
    if direction == "south":
        return (-vx, -vy)
    if direction == "west":
        return (vy, -vx)
    raise ValueError(f"Unsupported cardinal direction: {direction!r}")


def drill_drop_position(
    drill_x: float,
    drill_y: float,
    direction: Any,
    *,
    drill_name: str = "burner-mining-drill",
) -> tuple[float, float]:
    """Return exact Factorio 2.1 `(drop_x, drop_y)` world position for a mining drill."""
    d = _normalize_cardinal_direction(direction)
    base_vx, base_vy = DRILL_DROP_VECTORS_NORTH.get(drill_name, (-0.35, -1.3))
    rx, ry = _rotate_cw(base_vx, base_vy, d)
    return (round(float(drill_x) + rx, 2), round(float(drill_y) + ry, 2))


def drill_drop_tile(
    drill_x: float,
    drill_y: float,
    direction: Any,
    *,
    drill_name: str = "burner-mining-drill",
) -> tuple[int, int]:
    """Return integer tile `(tile_x, tile_y)` receiving a mining drill's dropped ore."""
    px, py = drill_drop_position(drill_x, drill_y, direction, drill_name=drill_name)
    return (math.floor(px), math.floor(py))


def adjacent_furnace_center(
    drill_x: float,
    drill_y: float,
    direction: Any,
    *,
    drill_name: str = "burner-mining-drill",
    furnace_name: str = "stone-furnace",
) -> tuple[float, float]:
    """Return flush 2D center `(fx, fy)` for placing a furnace directly at a drill's output."""
    d = _normalize_cardinal_direction(direction)
    ux, uy = DIRECTION_VECTORS[d]
    dw, dh = ENTITIES.get(drill_name, {}).get("size", (2, 2))
    fw, fh = ENTITIES.get(furnace_name, {}).get("size", (2, 2))
    fx = float(drill_x) + ux * (dw + fw) / 2.0
    fy = float(drill_y) + uy * (dh + fh) / 2.0
    return (round(fx, 2), round(fy, 2))


def is_point_in_entity(
    px: float,
    py: float,
    entity_x: float,
    entity_y: float,
    *,
    entity_name: str = "stone-furnace",
    eps: float = 1e-4,
) -> bool:
    """Return True if point `(px, py)` falls within the entity's 2D footprint."""
    w, h = ENTITIES.get(entity_name, {}).get("size", (2, 2))
    half_w, half_h = float(w) / 2.0, float(h) / 2.0
    return (
        float(entity_x) - half_w - eps <= float(px) <= float(entity_x) + half_w + eps
        and float(entity_y) - half_h - eps <= float(py) <= float(entity_y) + half_h + eps
    )


def is_drill_feeding_furnace(
    drill: Mapping[str, Any],
    furnace: Mapping[str, Any],
) -> bool:
    """Verify whether a mining drill's directional output feeds directly into a furnace."""
    dpos = drill.get("position")
    fpos = furnace.get("position")
    if not isinstance(dpos, Mapping) or not isinstance(fpos, Mapping):
        return False
    if "x" not in dpos or "y" not in dpos or "x" not in fpos or "y" not in fpos:
        return False

    dname = str(drill.get("name") or "burner-mining-drill")
    fname = str(furnace.get("name") or "stone-furnace")
    dx, dy = float(dpos["x"]), float(dpos["y"])
    fx, fy = float(fpos["x"]), float(fpos["y"])

    # Entities must not overlap each other
    if check_grid_overlap(
        [
            {"name": dname, "x": dx, "y": dy},
            {"name": fname, "x": fx, "y": fy},
        ]
    ):
        return False

    # Engine-reported drop_target_unit_number match is authoritative when present
    dt_un = drill.get("drop_target_unit_number")
    f_un = furnace.get("unit_number")
    if dt_un is not None and f_un is not None:
        return int(dt_un) == int(f_un)

    # Otherwise check drop_position (engine-reported or computed from position + direction)
    raw_dp = drill.get("drop_position")
    if isinstance(raw_dp, Mapping) and "x" in raw_dp and "y" in raw_dp:
        px, py = float(raw_dp["x"]), float(raw_dp["y"])
    else:
        raw_dir = drill.get("direction")
        if raw_dir is None:
            raw_dir = drill.get("direction_id")
        try:
            px, py = drill_drop_position(dx, dy, raw_dir, drill_name=dname)
        except ValueError:
            return False

    return is_point_in_entity(px, py, fx, fy, entity_name=fname)


def unlock_requirements(recipe_name: str) -> list[dict[str, Any]]:
    """Return the ordered Factorio 2.1 technology unlock chain required for `recipe_name`.

    Returns an empty list for tick-0 starter recipes (e.g. `stone-furnace`, `burner-mining-drill`).
    """
    target_tech: str | None = None
    all_techs: dict[str, dict[str, Any]] = {**TRIGGER_TECHNOLOGIES, **SCIENCE_TECHNOLOGIES}
    for tname, spec in all_techs.items():
        if recipe_name in spec.get("unlocks_recipes", ()):
            target_tech = tname
            break
    if target_tech is None:
        return []

    ordered: list[dict[str, Any]] = []
    visited: set[str] = set()

    def visit(tname: str) -> None:
        if tname in visited or tname not in all_techs:
            return
        visited.add(tname)
        spec = all_techs[tname]
        for pre in spec.get("prerequisites", ()):
            visit(pre)
        entry: dict[str, Any] = {
            "technology": tname,
            "prerequisites": list(spec.get("prerequisites", ())),
            "unlocks_recipes": list(spec.get("unlocks_recipes", ())),
        }
        if "research_trigger" in spec:
            entry["research_trigger"] = dict(spec["research_trigger"])
        if "unit" in spec:
            entry["unit"] = dict(spec["unit"])
        ordered.append(entry)

    visit(target_tech)
    return ordered


def steam_power_layout(
    pump_x: float,
    pump_y: float,
    pump_direction: Any,
) -> dict[str, dict[str, Any]]:
    """Compute exact flush Factorio 2.1.25 placement coordinates for pump -> boiler -> steam-engine -> pole + lab.

    Zero pipes needed when the shoreline has open ground adjacent to the pump.
    """
    d = _normalize_cardinal_direction(pump_direction)
    px, py = float(pump_x), float(pump_y)
    if d == "west":
        # Water on west, pump outputs east into boiler west water port
        return {
            "offshore-pump": {"x": round(px, 2), "y": round(py, 2), "direction": "west"},
            "boiler": {"x": round(px + 2.0, 2), "y": round(py - 0.5, 2), "direction": "north"},
            "steam-engine": {"x": round(px + 2.0, 2), "y": round(py - 4.0, 2), "direction": "north"},
            "small-electric-pole": {"x": round(px + 4.0, 2), "y": round(py - 4.0, 2), "direction": "north"},
            "lab": {"x": round(px + 6.0, 2), "y": round(py - 4.0, 2), "direction": "north"},
        }
    if d == "east":
        # Water on east, pump outputs west into boiler east water port
        return {
            "offshore-pump": {"x": round(px, 2), "y": round(py, 2), "direction": "east"},
            "boiler": {"x": round(px - 2.0, 2), "y": round(py - 0.5, 2), "direction": "north"},
            "steam-engine": {"x": round(px - 2.0, 2), "y": round(py - 4.0, 2), "direction": "north"},
            "small-electric-pole": {"x": round(px - 4.0, 2), "y": round(py - 4.0, 2), "direction": "north"},
            "lab": {"x": round(px - 6.0, 2), "y": round(py - 4.0, 2), "direction": "north"},
        }
    if d == "north":
        # Water on north, pump outputs south into boiler north water port
        return {
            "offshore-pump": {"x": round(px, 2), "y": round(py, 2), "direction": "north"},
            "boiler": {"x": round(px + 0.5, 2), "y": round(py + 2.0, 2), "direction": "east"},
            "steam-engine": {"x": round(px + 4.0, 2), "y": round(py + 2.0, 2), "direction": "east"},
            "small-electric-pole": {"x": round(px + 4.0, 2), "y": round(py + 4.0, 2), "direction": "north"},
            "lab": {"x": round(px + 4.0, 2), "y": round(py + 6.0, 2), "direction": "north"},
        }
    # d == "south": water on south, pump outputs north into boiler south water port
    return {
        "offshore-pump": {"x": round(px, 2), "y": round(py, 2), "direction": "south"},
        "boiler": {"x": round(px + 0.5, 2), "y": round(py - 2.0, 2), "direction": "east"},
        "steam-engine": {"x": round(px + 4.0, 2), "y": round(py - 2.0, 2), "direction": "east"},
        "small-electric-pole": {"x": round(px + 4.0, 2), "y": round(py - 4.0, 2), "direction": "north"},
        "lab": {"x": round(px + 4.0, 2), "y": round(py - 6.0, 2), "direction": "north"},
    }


def offshore_pump_output_tile(
    pump_x: float,
    pump_y: float,
    pump_direction: Any,
) -> tuple[float, float]:
    """Return the exact land tile center receiving water output from an offshore-pump.

    In Factorio 2.1, an offshore-pump's `direction` faces the water shoreline, so its
    water pipe connection exits on the opposite cardinal side (1 tile inland).
    """
    d = _normalize_cardinal_direction(pump_direction)
    ux, uy = DIRECTION_VECTORS[d]
    return (round(float(pump_x) - ux * 1.0, 2), round(float(pump_y) - uy * 1.0, 2))


def steam_power_piped_layout(
    pump_x: float,
    pump_y: float,
    pump_direction: Any,
    *,
    pipe_run: int = 0,
) -> dict[str, Any]:
    """Compute exact Factorio 2.1.25 coordinates for pump -> [pipes] -> boiler -> steam-engine -> pole + lab.

    Generalizes `steam_power_layout` with `pipe_run >= 0` straight `pipe` tiles between the
    `offshore-pump` output and the `boiler` water port (useful when the shoreline curves).
    When `pipe_run == 0`, returns the exact same flush positions as `steam_power_layout` with `pipes=[]`.
    """
    n_pipes = int(pipe_run)
    if n_pipes < 0:
        raise ValueError("pipe_run must be non-negative")
    d = _normalize_cardinal_direction(pump_direction)
    # Inland unit vector is opposite to pump_direction (which points into water).
    ux, uy = DIRECTION_VECTORS[d]
    ix, iy = -ux, -uy
    base = steam_power_layout(pump_x, pump_y, d)
    pipes: list[dict[str, Any]] = []
    for step in range(1, n_pipes + 1):
        pipes.append(
            {
                "x": round(float(pump_x) + ix * float(step), 2),
                "y": round(float(pump_y) + iy * float(step), 2),
                "direction": "north",
            }
        )
    shift_x = ix * float(n_pipes)
    shift_y = iy * float(n_pipes)
    out: dict[str, Any] = {
        "offshore-pump": dict(base["offshore-pump"]),
        "pipes": pipes,
    }
    for key in ("boiler", "steam-engine", "small-electric-pole", "lab"):
        spec = dict(base[key])
        spec["x"] = round(float(spec["x"]) + shift_x, 2)
        spec["y"] = round(float(spec["y"]) + shift_y, 2)
        out[key] = spec
    return out


def boiler_steam_engine_center(
    boiler_x: float,
    boiler_y: float,
    boiler_direction: Any,
) -> tuple[float, float, str]:
    """Return flush `(engine_x, engine_y, engine_dir)` connected directly to a boiler's steam output."""
    d = _normalize_cardinal_direction(boiler_direction)
    bx, by = float(boiler_x), float(boiler_y)
    if d == "north":
        return (round(bx, 2), round(by - 3.5, 2), "north")
    if d == "south":
        return (round(bx, 2), round(by + 3.5, 2), "south")
    if d == "east":
        return (round(bx + 3.5, 2), round(by, 2), "east")
    return (round(bx - 3.5, 2), round(by, 2), "west")


def inserter_positions(
    inserter_x: float,
    inserter_y: float,
    direction: Any,
    *,
    inserter_name: str = "inserter",
) -> dict[str, tuple[float, float]]:
    """Return verified Factorio 2.1 `(pickup, drop)` positions for an inserter.

    In Factorio 2.1 `create_entity`, an inserter's `direction` points toward its PICKUP side
    (e.g. `direction='east'` picks up from `(+1, 0)` and drops to `(-1.2, 0)`).
    """
    d = _normalize_cardinal_direction(direction)
    ux, uy = DIRECTION_VECTORS[d]
    spec = ENTITIES.get(inserter_name, {})
    pick_r = float(spec.get("pickup_reach", 1.0))
    drop_r = float(spec.get("drop_reach", 1.2))
    ix, iy = float(inserter_x), float(inserter_y)
    return {
        "pickup": (round(ix + ux * pick_r, 2), round(iy + uy * pick_r, 2)),
        "drop": (round(ix - ux * drop_r, 2), round(iy - uy * drop_r, 2)),
    }


def inserter_direction_for_transfer(
    src_pos: tuple[float, float] | Mapping[str, float],
    dst_pos: tuple[float, float] | Mapping[str, float],
) -> str:
    """Return the exact Factorio 2.1 inserter `direction` to move items from `src_pos` to `dst_pos`.

    Because Factorio 2.1 `inserter.direction` faces the pickup side, moving west->east uses `'west'`,
    east->west uses `'east'`, north->south uses `'north'`, and south->north uses `'south'`.
    """
    sx = float(src_pos["x"]) if isinstance(src_pos, Mapping) else float(src_pos[0])
    sy = float(src_pos["y"]) if isinstance(src_pos, Mapping) else float(src_pos[1])
    dx = float(dst_pos["x"]) if isinstance(dst_pos, Mapping) else float(dst_pos[0])
    dy = float(dst_pos["y"]) if isinstance(dst_pos, Mapping) else float(dst_pos[1])
    vx = sx - dx
    vy = sy - dy
    if abs(vx) >= abs(vy):
        return "east" if vx > 0 else "west"
    return "south" if vy > 0 else "north"


def is_entity_in_pole_supply(
    pole_x: float,
    pole_y: float,
    entity_x: float,
    entity_y: float,
    *,
    entity_name: str = "lab",
    pole_name: str = "small-electric-pole",
    eps: float = 1e-4,
) -> bool:
    """Return True if an electric pole's square supply area overlaps an entity's 2D footprint."""
    supply_r = float(ENTITIES.get(pole_name, {}).get("supply_radius", 2.5))
    w, h = ENTITIES.get(entity_name, {}).get("size", (1, 1))
    half_w, half_h = float(w) / 2.0, float(h) / 2.0
    px, py = float(pole_x), float(pole_y)
    ex, ey = float(entity_x), float(entity_y)
    return (
        abs(ex - px) <= supply_r + half_w + eps
        and abs(ey - py) <= supply_r + half_h + eps
    )


def can_poles_connect(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    *,
    pole_name: str = "small-electric-pole",
) -> bool:
    """Return True if two electric poles are within automatic copper wire connection reach."""
    wire_r = float(ENTITIES.get(pole_name, {}).get("wire_reach", 7.5))
    return math.hypot(float(bx) - float(ax), float(by) - float(ay)) <= wire_r + 1e-6


def red_science_auto_layout(
    lab_x: float,
    lab_y: float,
    *,
    side: str = "east",
) -> dict[str, dict[str, Any]]:
    """Compute a compact, zero-overlap powered red-science automation cell adjacent to a 3x3 lab.

    Places `input_chest -> input_inserter -> assembling-machine-1 (automation-science-pack) ->
    output_inserter -> lab`, plus one `small-electric-pole` covering both inserters and the assembler
    while staying within 7.5-tile wire reach of a steam-power pole on the opposite side of the lab.
    """
    d = _normalize_cardinal_direction(side)
    ux, uy = DIRECTION_VECTORS[d]
    # Perpendicular unit vector for the electric pole (offset 2 tiles alongside assembler)
    px_off, py_off = (-uy, ux) if (ux != 0) else (1, 0)
    if d == "east":
        px_off, py_off = (0, 1)
    elif d == "west":
        px_off, py_off = (0, 1)
    elif d == "south":
        px_off, py_off = (1, 0)
    elif d == "north":
        px_off, py_off = (1, 0)

    lx, ly = float(lab_x), float(lab_y)
    out_ins_x, out_ins_y = round(lx + ux * 2.0, 2), round(ly + uy * 2.0, 2)
    asm_x, asm_y = round(lx + ux * 4.0, 2), round(ly + uy * 4.0, 2)
    in_ins_x, in_ins_y = round(lx + ux * 6.0, 2), round(ly + uy * 6.0, 2)
    chest_x, chest_y = round(lx + ux * 7.0, 2), round(ly + uy * 7.0, 2)
    pole_x, pole_y = round(asm_x + px_off * 2.0, 2), round(asm_y + py_off * 2.0, 2)

    # Inserters pick from `side` (further from lab) and drop toward `lab` -> direction == `d`.
    ins_dir = inserter_direction_for_transfer((asm_x, asm_y), (lx, ly))
    return {
        "lab": {"x": round(lx, 2), "y": round(ly, 2), "direction": "north"},
        "output_inserter": {"x": out_ins_x, "y": out_ins_y, "direction": ins_dir, "item": "inserter"},
        "assembling-machine-1": {
            "x": asm_x,
            "y": asm_y,
            "direction": "north",
            "recipe": "automation-science-pack",
        },
        "input_inserter": {"x": in_ins_x, "y": in_ins_y, "direction": ins_dir, "item": "inserter"},
        "input_chest": {"x": chest_x, "y": chest_y, "direction": "north", "item": "wooden-chest"},
        "small-electric-pole": {"x": pole_x, "y": pole_y, "direction": "north"},
    }


def green_science_auto_layout(
    lab_x: float,
    lab_y: float,
    *,
    side: str = "south",
) -> dict[str, dict[str, Any]]:
    """Compute a compact, zero-overlap powered green-science automation cell adjacent to a 3x3 lab.

    In vanilla Factorio 2.1.25, `logistic-science-pack` requires `1 transport-belt + 1 inserter`.
    This layout places:
    - `green_assembler` (`logistic-science-pack`) -> `green_to_lab_inserter` -> `lab`
    - `belt_assembler` (`transport-belt`) -> `belt_to_green_inserter` -> `green_assembler`,
      fed by `belt_input_chest` -> `belt_input_inserter`
    - `inserter_assembler` (`inserter`) -> `inserter_to_green_inserter` -> `green_assembler`
    - 2 `small-electric-pole`s (`pole_1`, `pole_2`, wire distance 5.0 <= 7.5) covering every
      machine and inserter with >= 1.0 tile supply margin.
    """
    d = _normalize_cardinal_direction(side)
    ux, uy = DIRECTION_VECTORS[d]
    px_off, py_off = (0, 1) if d in ("east", "west") else (1, 0)

    lx, ly = float(lab_x), float(lab_y)

    def _pt(du: float, dp: float) -> tuple[float, float]:
        return (round(lx + ux * du + px_off * dp, 2), round(ly + uy * du + py_off * dp, 2))

    green_ins = _pt(2.0, 0.0)
    green_asm = _pt(4.0, 0.0)
    belt_ins = _pt(6.0, 0.0)
    belt_asm = _pt(8.0, 0.0)
    belt_in_ins = _pt(8.0, 2.0)
    belt_in_chest = _pt(8.0, 3.0)
    ins_to_green = _pt(4.0, 2.0)
    ins_asm = _pt(4.0, 4.0)
    pole_1 = _pt(3.0, -2.0)
    pole_2 = _pt(6.0, 2.0)

    return {
        "lab": {"x": round(lx, 2), "y": round(ly, 2), "direction": "north"},
        "green_to_lab_inserter": {
            "x": green_ins[0],
            "y": green_ins[1],
            "direction": inserter_direction_for_transfer(green_asm, (lx, ly)),
            "item": "inserter",
        },
        "green_assembler": {
            "x": green_asm[0],
            "y": green_asm[1],
            "direction": "north",
            "item": "assembling-machine-1",
            "recipe": "logistic-science-pack",
        },
        "belt_to_green_inserter": {
            "x": belt_ins[0],
            "y": belt_ins[1],
            "direction": inserter_direction_for_transfer(belt_asm, green_asm),
            "item": "inserter",
        },
        "belt_assembler": {
            "x": belt_asm[0],
            "y": belt_asm[1],
            "direction": "north",
            "item": "assembling-machine-1",
            "recipe": "transport-belt",
        },
        "belt_input_inserter": {
            "x": belt_in_ins[0],
            "y": belt_in_ins[1],
            "direction": inserter_direction_for_transfer(belt_in_chest, belt_asm),
            "item": "inserter",
        },
        "belt_input_chest": {
            "x": belt_in_chest[0],
            "y": belt_in_chest[1],
            "direction": "north",
            "item": "wooden-chest",
        },
        "inserter_to_green_inserter": {
            "x": ins_to_green[0],
            "y": ins_to_green[1],
            "direction": inserter_direction_for_transfer(ins_asm, green_asm),
            "item": "inserter",
        },
        "inserter_assembler": {
            "x": ins_asm[0],
            "y": ins_asm[1],
            "direction": "north",
            "item": "assembling-machine-1",
            "recipe": "inserter",
        },
        "pole_1": {"x": pole_1[0], "y": pole_1[1], "direction": "north", "item": "small-electric-pole"},
        "pole_2": {"x": pole_2[0], "y": pole_2[1], "direction": "north", "item": "small-electric-pole"},
    }


def green_science_material_budget(
    green_packs: int = 10,
    *,
    red_packs_for_unlock: int = 85,
    inventory: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Compute exact Factorio 2.1.25 material needs for unlocking & producing green science packs.

    Defaults to `red_packs_for_unlock=85` (10 for `automation` + 75 for `logistic-science-pack`)
    plus `green_packs` of `logistic-science-pack` (`1 transport-belt + 1 inserter` each) and
    matching `automation-science-pack` for green research.
    """
    gp = max(0, int(green_packs))
    rp = max(0, int(red_packs_for_unlock)) + gp
    inv = {str(k): int(v) for k, v in (inventory or {}).items() if int(v) > 0}
    belt_crafts = math.ceil(gp / 2) if gp > 0 else 0
    intermediates = {
        "transport-belt": gp,
        "transport-belt_crafts": belt_crafts,
        "inserter": gp,
        "iron-gear-wheel": rp + belt_crafts + gp,
        "electronic-circuit": gp,
    }
    # Combined raw ores/plates calculation
    raw_red = total_raw_materials("automation-science-pack", rp, expand_smelting=False, inventory=inv)
    raw_green = total_raw_materials("logistic-science-pack", gp, expand_smelting=False)
    combined_plates: dict[str, int] = {}
    for src in (raw_red, raw_green):
        for k, v in src.items():
            combined_plates[k] = combined_plates.get(k, 0) + int(v)
    return {
        "red_science_packs_total": rp,
        "green_science_packs": gp,
        "intermediates": intermediates,
        "plates_needed": dict(sorted(combined_plates.items())),
        "unlock_techs": {
            "automation": {"red_packs": 10, "time_s_per_pack": 10.0},
            "logistic-science-pack": {"red_packs": 75, "time_s_per_pack": 5.0},
        },
        "immediate_green_techs": ["landfill", "circuit-network", "toolbelt"],
    }
