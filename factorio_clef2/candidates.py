"""Pure game-state legality filter & deterministic candidate action generator for Factorio 2.1.25.

Generates a bounded, compact, deterministic set of currently executable legal candidate
actions from a normalized `get_state` observation JSON for Clef-2 `/v1/systemone` `choice`
questions. Candidate generation NEVER cheats or hardcodes a winning sequence; it only filters
actions that are legal given current inventory, reach/build distance, nearby resources,
nearby entities, and unlocked recipes.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .factorio_recipes import (
    adjacent_furnace_center,
    boiler_steam_engine_center,
    green_science_auto_layout,
    inserter_direction_for_transfer,
    is_drill_feeding_furnace,
    offshore_pump_output_tile,
    red_science_auto_layout,
    steam_power_layout,
)

# Vanilla Factorio 2.1 base-game prototype facts (pure legality metadata, not a policy).
FUEL_ITEMS: tuple[str, ...] = (
    "coal",
    "wood",
    "solid-fuel",
    "rocket-fuel",
    "nuclear-fuel",
)

SMELTABLE_ITEMS: tuple[str, ...] = (
    "iron-ore",
    "copper-ore",
    "stone",
    "iron-plate",
)

NON_HAND_MINEABLE_RESOURCES: frozenset[str] = frozenset(
    {
        "crude-oil",
        "uranium-ore",
        "sulfuric-acid-geyser",
        "fluorine-vent",
        "lithium-brine",
    }
)

MINING_DRILL_ITEMS: frozenset[str] = frozenset(
    {
        "burner-mining-drill",
        "electric-mining-drill",
    }
)

GENERAL_PLACEABLE_ITEMS: frozenset[str] = frozenset(
    {
        "stone-furnace",
        "steel-furnace",
        "wooden-chest",
        "iron-chest",
        "steel-chest",
        "transport-belt",
        "underground-belt",
        "splitter",
        "burner-inserter",
        "inserter",
        "long-handed-inserter",
        "fast-inserter",
        "assembling-machine-1",
        "assembling-machine-2",
        "small-electric-pole",
        "medium-electric-pole",
        "pipe",
        "pipe-to-ground",
        "offshore-pump",
        "boiler",
        "steam-engine",
        "lab",
        "radar",
        "gun-turret",
        "stone-wall",
    }
)

SCIENCE_PACK_ITEMS: tuple[str, ...] = (
    "automation-science-pack",
    "logistic-science-pack",
    "military-science-pack",
    "chemical-science-pack",
    "production-science-pack",
    "utility-science-pack",
    "space-science-pack",
)

# Direct hand-crafting recipe ingredients & product output count (vanilla Factorio 2.1).
HAND_CRAFT_RECIPES: dict[str, tuple[dict[str, int], int]] = {
    "stone-furnace": ({"stone": 5}, 1),
    "wooden-chest": ({"wood": 2}, 1),
    "iron-chest": ({"iron-plate": 8}, 1),
    "iron-gear-wheel": ({"iron-plate": 2}, 1),
    "iron-stick": ({"iron-plate": 1}, 2),
    "copper-cable": ({"copper-plate": 1}, 2),
    "electronic-circuit": ({"iron-plate": 1, "copper-cable": 3}, 1),
    "burner-mining-drill": ({"iron-gear-wheel": 3, "stone-furnace": 1, "iron-plate": 3}, 1),
    "burner-inserter": ({"iron-plate": 1, "iron-gear-wheel": 1}, 1),
    "inserter": ({"electronic-circuit": 1, "iron-gear-wheel": 1, "iron-plate": 1}, 1),
    "transport-belt": ({"iron-plate": 1, "iron-gear-wheel": 1}, 2),
    "pipe": ({"iron-plate": 1}, 1),
    "small-electric-pole": ({"wood": 1, "copper-cable": 2}, 2),
    "offshore-pump": ({"iron-gear-wheel": 2, "pipe": 3}, 1),
    "boiler": ({"stone-furnace": 1, "pipe": 4}, 1),
    "steam-engine": ({"iron-gear-wheel": 8, "pipe": 5, "iron-plate": 10}, 1),
    "electric-mining-drill": ({"electronic-circuit": 3, "iron-gear-wheel": 5, "iron-plate": 10}, 1),
    "assembling-machine-1": ({"electronic-circuit": 3, "iron-gear-wheel": 5, "iron-plate": 9}, 1),
    "long-handed-inserter": ({"iron-gear-wheel": 1, "iron-plate": 1, "inserter": 1}, 1),
    "fast-inserter": ({"iron-plate": 2, "electronic-circuit": 2, "inserter": 1}, 1),
    "automation-science-pack": ({"copper-plate": 1, "iron-gear-wheel": 1}, 1),
    "logistic-science-pack": ({"inserter": 1, "transport-belt": 1}, 1),
    "lab": ({"electronic-circuit": 10, "iron-gear-wheel": 10, "transport-belt": 4}, 1),
    "stone-wall": ({"stone-brick": 5}, 1),
}

# Recipes available from tick 0 in vanilla Factorio 2.1 (used only when state omits available_recipes).
DEFAULT_STARTER_RECIPES: frozenset[str] = frozenset(
    {
        "stone-furnace",
        "wooden-chest",
        "iron-chest",
        "iron-gear-wheel",
        "iron-stick",
        "copper-cable",
        "electronic-circuit",
        "burner-mining-drill",
        "burner-inserter",
        "inserter",
        "transport-belt",
        "pipe",
        "small-electric-pole",
        "offshore-pump",
        "boiler",
        "steam-engine",
        "electric-mining-drill",
        "automation-science-pack",
        "lab",
    }
)

ASSEMBLER_DEFAULT_RECIPES: tuple[str, ...] = (
    "logistic-science-pack",
    "automation-science-pack",
    "transport-belt",
    "inserter",
    "iron-gear-wheel",
    "electronic-circuit",
    "copper-cable",
)

# Intermediate / pack / infrastructure recipes that benefit from 5x / 10x player-equivalent bulk crafting.
BULK_CRAFT_RECIPES: frozenset[str] = frozenset(
    {
        "automation-science-pack",
        "logistic-science-pack",
        "electronic-circuit",
        "iron-gear-wheel",
        "copper-cable",
        "pipe",
        "transport-belt",
        "inserter",
        "small-electric-pole",
        "stone-furnace",
    }
)

# High-priority bulk recipes emitted alongside x1 in the primary craft pass.
PRIMARY_BULK_CRAFT_RECIPES: frozenset[str] = frozenset(
    {
        "automation-science-pack",
        "logistic-science-pack",
        "electronic-circuit",
        "iron-gear-wheel",
        "copper-cable",
        "pipe",
        "transport-belt",
        "inserter",
    }
)

# Key automation / logistics items allowed for insertion into player-placed non-delivery chests.
CHEST_AUTOMATION_ITEMS: tuple[str, ...] = (
    "copper-plate",
    "iron-gear-wheel",
    "iron-plate",
    "electronic-circuit",
    "transport-belt",
    "inserter",
    "automation-science-pack",
    "logistic-science-pack",
    "copper-cable",
    "coal",
)

_NATURAL_OBSTACLE_PREFIXES: tuple[str, ...] = (
    "tree-",
    "dead-",
    "dry-",
    "big-rock",
    "huge-rock",
    "big-sand-rock",
)


def _is_natural_obstacle_tag(tag: Any) -> bool:
    s = str(tag or "").lower()
    return any(s.startswith(pref) for pref in _NATURAL_OBSTACLE_PREFIXES)


@dataclass(frozen=True)
class CandidateAction:
    """One deterministic legal candidate action."""

    key: str
    category: str
    description: str
    action: dict[str, Any]

    def to_summary(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "category": self.category,
            "description": self.description,
            "action": dict(self.action),
        }


@dataclass(frozen=True)
class CandidateSet:
    """Collection of legal candidate actions for one decision step."""

    candidates: tuple[CandidateAction, ...]

    @property
    def criteria(self) -> dict[str, str]:
        """Mapping `{candidate_key: description}` ready for `/v1/systemone` `choice` criteria."""
        return {c.key: c.description for c in self.candidates}

    @property
    def action_map(self) -> dict[str, dict[str, Any]]:
        """Mapping `{candidate_key: executable_action_dict}`."""
        return {c.key: dict(c.action) for c in self.candidates}

    def summary_list(self) -> list[dict[str, str]]:
        """Compact summary list for `b_dynamic` state inclusion."""
        return [
            {"key": c.key, "category": c.category, "description": c.description}
            for c in self.candidates
        ]

    def format_numbered_list(self) -> str:
        """Render indexed `[0..K-1]` legal candidates for Candidate-Constrained S2 prompts."""
        lines: list[str] = []
        for idx, c in enumerate(self.candidates):
            act_json = json.dumps(c.action, separators=(",", ":"), ensure_ascii=False)
            lines.append(f"[{idx}] ({c.category}) {c.description} | {act_json}")
        return "\n".join(lines)

    def get(self, key: str) -> CandidateAction | None:
        for c in self.candidates:
            if c.key == key:
                return c
        return None

    def __len__(self) -> int:
        return len(self.candidates)


def _round2(value: float) -> float:
    return round(float(value), 2)


def _dist(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    dx = float(b.get("x", 0.0)) - float(a.get("x", 0.0))
    dy = float(b.get("y", 0.0)) - float(a.get("y", 0.0))
    return math.hypot(dx, dy)


def _canonical_action_key(action: Mapping[str, Any]) -> str:
    return json.dumps(dict(action), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _consume_for_recipe(
    recipe_name: str,
    count: int,
    inv: dict[str, int],
    enabled: frozenset[str],
    visiting: frozenset[str] = frozenset(),
) -> bool:
    """Recursively simulate whether `count` crafts of `recipe_name` are legal from `inv`."""
    if recipe_name not in HAND_CRAFT_RECIPES or recipe_name not in enabled:
        return False
    if recipe_name in visiting or count <= 0:
        return False
    ingredients, _ = HAND_CRAFT_RECIPES[recipe_name]
    next_visiting = visiting | {recipe_name}
    for ing_name, per_craft in ingredients.items():
        needed = per_craft * count
        have = inv.get(ing_name, 0)
        if have >= needed:
            inv[ing_name] = have - needed
            continue
        shortfall = needed - have
        inv[ing_name] = 0
        if ing_name not in HAND_CRAFT_RECIPES or ing_name not in enabled:
            return False
        _, prod_qty = HAND_CRAFT_RECIPES[ing_name]
        sub_crafts = (shortfall + prod_qty - 1) // prod_qty
        if not _consume_for_recipe(ing_name, sub_crafts, inv, enabled, next_visiting):
            return False
        surplus = sub_crafts * prod_qty - shortfall
        if surplus > 0:
            inv[ing_name] = inv.get(ing_name, 0) + surplus
    return True


def max_craftable_count(
    recipe_name: str,
    inventory: Mapping[str, int],
    enabled_recipes: frozenset[str],
    *,
    cap: int = 10,
) -> int:
    """Return max legal hand-craft count (up to `cap`) given current inventory & enabled recipes."""
    if recipe_name not in HAND_CRAFT_RECIPES or recipe_name not in enabled_recipes:
        return 0
    sim = {k: int(v) for k, v in inventory.items() if int(v) > 0}
    crafted = 0
    for _ in range(cap):
        snapshot = dict(sim)
        if _consume_for_recipe(recipe_name, 1, sim, enabled_recipes):
            crafted += 1
        else:
            sim = snapshot
            break
    return crafted


class CandidateActionGenerator:
    """Deterministic legality-based candidate action generator for Factorio 2.1.25."""

    _CATEGORY_ORDER: tuple[str, ...] = (
        "take",
        "insert",
        "place",
        "mine",
        "craft",
        "walk",
        "configure",
        "wait",
    )

    def __init__(
        self,
        *,
        max_candidates: int = 16,
        mine_batch_size: int = 5,
        mine_batch_sizes: Sequence[int] | None = None,
        insert_take_cap: int = 50,
        craft_batch_sizes: Sequence[int] = (1, 5, 10),
        wait_working_ticks: int = 240,
        wait_idle_ticks: int = 60,
        use_ai_coords: bool = False,
    ) -> None:
        if max_candidates < 1 or max_candidates > 64:
            raise ValueError("max_candidates must be in [1, 64]")
        if mine_batch_size < 1:
            raise ValueError("mine_batch_size must be positive")
        if insert_take_cap < 1:
            raise ValueError("insert_take_cap must be positive")
        if wait_working_ticks < 1 or wait_idle_ticks < 1:
            raise ValueError("wait ticks must be positive")
        if mine_batch_sizes is None:
            raw_mine_sizes = [mine_batch_size, 15, 25]
        else:
            raw_mine_sizes = [int(s) for s in mine_batch_sizes]
            if not raw_mine_sizes:
                raise ValueError("mine_batch_sizes must be non-empty")
        dedup_mine: list[int] = []
        for s in raw_mine_sizes:
            if s < 1 or s > 50:
                raise ValueError("mine_batch_sizes entries must be in [1, 50]")
            if s not in dedup_mine:
                dedup_mine.append(s)
        dedup_craft: list[int] = []
        for c in craft_batch_sizes:
            ci = int(c)
            if ci < 1 or ci > 50:
                raise ValueError("craft_batch_sizes entries must be in [1, 50]")
            if ci not in dedup_craft:
                dedup_craft.append(ci)
        if not dedup_craft:
            dedup_craft = [1]
        self.max_candidates = max_candidates
        self.mine_batch_size = int(dedup_mine[0])
        self.mine_batch_sizes = tuple(dedup_mine)
        self.insert_take_cap = int(insert_take_cap)
        self.craft_batch_sizes = tuple(sorted(dedup_craft))
        self.wait_working_ticks = wait_working_ticks
        self.wait_idle_ticks = wait_idle_ticks
        self.use_ai_coords = bool(use_ai_coords)

    def generate(
        self,
        state: Mapping[str, Any],
        *,
        goal: str = "",
        plan: Sequence[str] = (),
        excluded_actions: Sequence[Mapping[str, Any]] = (),
        blocked_place_coords: Sequence[tuple[str, float, float]] = (),
        known_entities: Sequence[Mapping[str, Any]] = (),
        known_resources: Sequence[Mapping[str, Any]] = (),
        ai_coords: Mapping[str, Mapping[str, Any]] | None = None,
        use_ai_coords: bool | None = None,
    ) -> CandidateSet:
        """Generate up to `max_candidates` legal, executable candidate actions from `state`."""
        _ = (goal, plan)  # Available for future context annotations; legality never depends on cheating.

        agent = state.get("agent") or {}
        pos = agent.get("position") or {"x": 0.0, "y": 0.0}
        ax, ay = float(pos.get("x", 0.0)), float(pos.get("y", 0.0))
        inv: dict[str, int] = {
            str(k): int(v) for k, v in (agent.get("inventory") or {}).items() if int(v) > 0
        }
        reach = float(agent.get("reach_distance") or 10.0)
        build_dist = float(agent.get("build_distance") or 10.0)

        nearby_resources: list[dict[str, Any]] = [
            dict(r) for r in (state.get("nearby_resources") or []) if isinstance(r, Mapping)
        ]
        nearby_entities: list[dict[str, Any]] = [
            dict(e) for e in (state.get("nearby_entities") or []) if isinstance(e, Mapping)
        ]
        scenario = state.get("scenario_info") or {}
        delivery_chests: list[dict[str, Any]] = [
            dict(c) for c in (scenario.get("delivery_chests") or []) if isinstance(c, Mapping)
        ]

        raw_recipes = state.get("available_recipes")
        if isinstance(raw_recipes, Sequence) and not isinstance(raw_recipes, (str, bytes)) and len(raw_recipes) > 0:
            enabled_recipes = frozenset(
                r["name"] if isinstance(r, Mapping) else str(r) for r in raw_recipes
            )
        else:
            enabled_recipes = DEFAULT_STARTER_RECIPES

        # Merge delivery chests into a unified reachable entity lookup while marking them.
        delivery_un_set = {
            int(c["unit_number"]) for c in delivery_chests if c.get("unit_number") is not None
        }
        entities_by_un: dict[int, dict[str, Any]] = {}
        for e in nearby_entities:
            un = e.get("unit_number")
            if un is None:
                continue
            un_int = int(un)
            ent = dict(e)
            if ent.get("distance") is None and isinstance(ent.get("position"), Mapping):
                ent["distance"] = _round2(_dist(pos, ent["position"]))
            entities_by_un[un_int] = ent
        for c in delivery_chests:
            un = c.get("unit_number")
            if un is None:
                continue
            un_int = int(un)
            cpos = c.get("position") or {"x": ax, "y": ay}
            cdist = _round2(_dist(pos, cpos))
            if un_int not in entities_by_un:
                entities_by_un[un_int] = {
                    "unit_number": un_int,
                    "name": "red-chest",
                    "type": "container",
                    "position": cpos,
                    "distance": cdist,
                    "inventories": {"chest": dict(c.get("contents") or {})}
                    if c.get("contents")
                    else {},
                }
            else:
                entities_by_un[un_int].setdefault("distance", cdist)

        live_entities = sorted(
            entities_by_un.values(),
            key=lambda e: (float(e.get("distance", 1e9)), int(e["unit_number"])),
        )

        # Merge out-of-radius persisted registry entities for `walk_to` candidates only.
        walk_entities_by_un: dict[int, dict[str, Any]] = dict(entities_by_un)
        for ke in known_entities:
            if not isinstance(ke, Mapping):
                continue
            un = ke.get("unit_number")
            kpos = ke.get("position")
            if un is None or not isinstance(kpos, Mapping) or "x" not in kpos or "y" not in kpos:
                continue
            un_int = int(un)
            if un_int in walk_entities_by_un:
                continue
            ent = dict(ke)
            ent["unit_number"] = un_int
            ent["distance"] = _round2(_dist(pos, kpos))
            ent["_from_registry"] = True
            walk_entities_by_un[un_int] = ent

        walk_entities = sorted(
            walk_entities_by_un.values(),
            key=lambda e: (float(e.get("distance", 1e9)), int(e["unit_number"])),
        )

        # Merge known resources (outside current resource scan radius) for drill-walk candidates.
        walk_resources: list[dict[str, Any]] = list(nearby_resources)
        visible_res_names = {str(r.get("name", "")) for r in nearby_resources}
        for kr in known_resources:
            if not isinstance(kr, Mapping):
                continue
            rname = str(kr.get("name", ""))
            if not rname or rname in visible_res_names:
                continue
            near = kr.get("nearest") or kr.get("center")
            if not isinstance(near, Mapping) or "x" not in near or "y" not in near:
                continue
            entry = dict(kr)
            entry["distance"] = _round2(_dist(pos, near))
            entry["_from_registry"] = True
            walk_resources.append(entry)

        buckets: dict[str, list[tuple[str, dict[str, Any]]]] = {
            cat: [] for cat in self._CATEGORY_ORDER
        }

        # 1. take_item (from reachable live entities with outputs / non-delivery chests)
        self._collect_take_candidates(buckets["take"], live_entities, delivery_un_set, reach)

        # 2. insert_item (into reachable live furnaces, burners, assemblers, labs, delivery chests)
        self._collect_insert_candidates(
            buckets["insert"],
            live_entities,
            delivery_un_set,
            inv,
            reach,
            scenario,
            enabled_recipes,
        )

        nearby_water = state.get("nearby_water") if isinstance(state.get("nearby_water"), Mapping) else None
        nearby_wood = state.get("nearby_wood") if isinstance(state.get("nearby_wood"), Mapping) else None

        # 3. place_entity (placeable items in inventory within build_distance)
        self._collect_place_candidates(
            buckets["place"],
            inv,
            ax,
            ay,
            build_dist,
            nearby_resources,
            live_entities=live_entities,
            nearby_water=nearby_water,
            enabled_recipes=enabled_recipes,
        )

        # 4. mine_nearest + clear_obstacles (unique visible hand-mineable resources & blocking trees/rocks)
        self._collect_mine_candidates(
            buckets["mine"],
            nearby_resources,
            scenario,
            inv,
            surface=str(state.get("surface") or ""),
            nearby_wood=nearby_wood,
            enabled_recipes=enabled_recipes,
            state=state,
            live_entities=live_entities,
            nearby_water=nearby_water,
            agent_pos=pos,
        )

        # 5. craft (hand-craftable recipes given current inventory & enabled recipes)
        self._collect_craft_candidates(buckets["craft"], inv, enabled_recipes)

        # 6. walk_to (out-of-reach delivery chests, live or registry entities, ore patches, water, or AI coords)
        effective_use_ai_coords = (
            self.use_ai_coords if use_ai_coords is None else bool(use_ai_coords)
        )
        self._collect_walk_candidates(
            buckets["walk"],
            walk_entities,
            delivery_un_set,
            walk_resources,
            inv,
            reach,
            build_dist,
            scenario=scenario,
            enabled_recipes=enabled_recipes,
            agent_pos=pos,
            ai_coords=ai_coords if effective_use_ai_coords else None,
            nearby_water=nearby_water,
        )

        # 7. configure (set_recipe on reachable live idle assembling-machines; start_research if listed)
        self._collect_configure_candidates(
            buckets["configure"],
            live_entities,
            reach,
            enabled_recipes,
            state,
        )

        # 8. wait_ticks (always legal; tailored duration when live machines are working or chests hold items)
        self._collect_wait_candidates(
            buckets["wait"],
            live_entities,
            delivery_chests,
        )

        excluded_keys = {_canonical_action_key(a) for a in excluded_actions}
        blocked_set = {
            (str(it), round(float(bx), 1), round(float(by), 1))
            for it, bx, by in blocked_place_coords
        }
        selected = self._select_budgeted(buckets, excluded_keys, blocked_place_coords=blocked_set)
        return CandidateSet(
            candidates=tuple(
                CandidateAction(
                    key=f"act_{idx:02d}",
                    category=cat,
                    description=desc,
                    action=act,
                )
                for idx, (cat, desc, act) in enumerate(selected)
            )
        )

    def _collect_take_candidates(
        self,
        out: list[tuple[str, dict[str, Any]]],
        entities: list[dict[str, Any]],
        delivery_un_set: set[int],
        reach: float,
    ) -> None:
        for e in entities:
            dist = float(e.get("distance", 1e9))
            if dist > reach:
                continue
            un = int(e["unit_number"])
            ename = str(e.get("name", "entity"))
            invs = e.get("inventories") or {}
            output_inv = invs.get("output") or {}
            for item_name in sorted(output_inv.keys()):
                qty = int(output_inv[item_name])
                if qty <= 0:
                    continue
                take_qty = min(qty, self.insert_take_cap)
                act = {
                    "cmd": "take_item",
                    "unit_number": un,
                    "item": item_name,
                    "count": take_qty,
                    "inventory_type": "output",
                }
                desc = f"take_item {item_name} x{take_qty} from {ename} #{un} output (dist={_round2(dist)})"
                out.append((desc, act))

            if un not in delivery_un_set:
                chest_inv = invs.get("chest") or {}
                for item_name in sorted(chest_inv.keys()):
                    qty = int(chest_inv[item_name])
                    if qty <= 0:
                        continue
                    take_qty = min(qty, self.insert_take_cap)
                    act = {
                        "cmd": "take_item",
                        "unit_number": un,
                        "item": item_name,
                        "count": take_qty,
                        "inventory_type": "chest",
                    }
                    desc = f"take_item {item_name} x{take_qty} from {ename} #{un} chest (dist={_round2(dist)})"
                    out.append((desc, act))

    def _collect_insert_candidates(
        self,
        out: list[tuple[str, dict[str, Any]]],
        entities: list[dict[str, Any]],
        delivery_un_set: set[int],
        inv: dict[str, int],
        reach: float,
        scenario: Mapping[str, Any],
        enabled_recipes: frozenset[str],
    ) -> None:
        if not inv:
            return
        required_map = scenario.get("required") or {}
        delivered_map = scenario.get("delivered") or {}
        delivery_inserted = False
        prioritized: list[tuple[int, int, str, dict[str, Any]]] = []
        seq = 0

        def _push(prio: int, desc: str, act: dict[str, Any]) -> None:
            nonlocal seq
            prioritized.append((prio, seq, desc, act))
            seq += 1

        reachable_furnaces = sum(
            1
            for e in entities
            if float(e.get("distance", 1e9)) <= reach
            and (str(e.get("type", "")) == "furnace" or "furnace" in str(e.get("name", "")))
        )
        has_nearby_automation = any(
            str(e.get("type", "")) in ("assembling-machine", "inserter")
            for e in entities
        )

        for e in entities:
            dist = float(e.get("distance", 1e9))
            if dist > reach:
                continue
            un = int(e["unit_number"])
            ename = str(e.get("name", "entity"))
            etype = str(e.get("type", ""))
            status = str(e.get("status") or "")
            invs = e.get("inventories") or {}
            burner_j = float(e.get("burner_fuel_j") or 0.0)

            # Scenario delivery chest (offer nearest reachable delivery chest to avoid 8x duplicate spam)
            if un in delivery_un_set or ename == "red-chest":
                if delivery_inserted:
                    continue
                added_for_chest = False
                for item_name in sorted(required_map.keys()):
                    have = inv.get(item_name, 0)
                    need = max(0, int(required_map[item_name]) - int(delivered_map.get(item_name, 0)))
                    if have > 0 and need > 0:
                        qty = min(have, need)
                        act = {
                            "cmd": "insert_item",
                            "unit_number": un,
                            "item": item_name,
                            "count": qty,
                            "inventory_type": "chest",
                        }
                        desc = (
                            f"insert_item {item_name} x{qty} into delivery {ename} #{un} "
                            f"(need={need}, dist={_round2(dist)})"
                        )
                        _push(0, desc, act)
                        added_for_chest = True
                if added_for_chest:
                    delivery_inserted = True
                continue

            # Furnace: fuel + compatible smeltable input (bulk up to insert_take_cap=50)
            if etype == "furnace" or "furnace" in ename:
                fuel_inv = invs.get("fuel") or {}
                fuel_total = sum(int(v) for v in fuel_inv.values())
                needs_fuel = fuel_total == 0 and (status == "no_fuel" or burner_j <= 0.0)
                if fuel_total < 50:
                    for fuel in FUEL_ITEMS:
                        have = inv.get(fuel, 0)
                        if have > 0:
                            qty = min(have, min(10, self.insert_take_cap))
                            act = {
                                "cmd": "insert_item",
                                "unit_number": un,
                                "item": fuel,
                                "count": qty,
                                "inventory_type": "fuel",
                            }
                            desc = (
                                f"insert_item {fuel} x{qty} fuel into {ename} #{un} "
                                f"(status={status or 'unknown'}, dist={_round2(dist)})"
                            )
                            _push(1 if needs_fuel else 3, desc, act)
                            break  # One fuel type per furnace keeps candidate list compact

                src_inv = invs.get("input") or {}
                existing_inputs = {k for k, v in src_inv.items() if int(v) > 0}
                for ore in SMELTABLE_ITEMS:
                    if ore == "iron-plate" and "steel-plate" not in enabled_recipes:
                        continue
                    have = inv.get(ore, 0)
                    if have <= 0:
                        continue
                    if existing_inputs and ore not in existing_inputs:
                        continue
                    qty = min(have, self.insert_take_cap)
                    act = {
                        "cmd": "insert_item",
                        "unit_number": un,
                        "item": ore,
                        "count": qty,
                        "inventory_type": "input",
                    }
                    desc = (
                        f"insert_item {ore} x{qty} input into {ename} #{un} "
                        f"(status={status or 'unknown'}, dist={_round2(dist)})"
                    )
                    _push(2, desc, act)
                    # When 2+ furnaces are reachable and holding >=20 ore, also offer half-split for parallel smelting
                    if reachable_furnaces >= 2 and have >= 20:
                        split_qty = min(have // 2, 25)
                        if 0 < split_qty < qty:
                            _push(
                                3,
                                f"insert_item {ore} x{split_qty} input (split) into {ename} #{un} "
                                f"(status={status or 'unknown'}, dist={_round2(dist)})",
                                {
                                    "cmd": "insert_item",
                                    "unit_number": un,
                                    "item": ore,
                                    "count": split_qty,
                                    "inventory_type": "input",
                                },
                            )
                continue

            # Burner drills / burner inserters / boilers: fuel
            if "burner" in ename or etype == "boiler":
                fuel_inv = invs.get("fuel") or {}
                fuel_total = sum(int(v) for v in fuel_inv.values())
                needs_fuel = fuel_total == 0 and (status == "no_fuel" or burner_j <= 0.0)
                if fuel_total < 50:
                    fuel_cap = min(25 if etype == "boiler" else 10, self.insert_take_cap)
                    for fuel in FUEL_ITEMS:
                        have = inv.get(fuel, 0)
                        if have > 0:
                            qty = min(have, fuel_cap)
                            act = {
                                "cmd": "insert_item",
                                "unit_number": un,
                                "item": fuel,
                                "count": qty,
                                "inventory_type": "fuel",
                            }
                            desc = (
                                f"insert_item {fuel} x{qty} fuel into {ename} #{un} "
                                f"(status={status or 'unknown'}, dist={_round2(dist)})"
                            )
                            _push(1 if needs_fuel else 3, desc, act)
                            break
                continue

            # Assembling machine: insert recipe ingredients (up to insert_take_cap=50)
            if etype == "assembling-machine":
                recipe = e.get("recipe")
                if isinstance(recipe, str) and recipe in HAND_CRAFT_RECIPES:
                    ings, _ = HAND_CRAFT_RECIPES[recipe]
                    for ing_name in sorted(ings.keys()):
                        have = inv.get(ing_name, 0)
                        if have > 0:
                            qty = min(have, self.insert_take_cap)
                            act = {
                                "cmd": "insert_item",
                                "unit_number": un,
                                "item": ing_name,
                                "count": qty,
                                "inventory_type": "input",
                            }
                            desc = (
                                f"insert_item {ing_name} x{qty} into {ename} #{un} "
                                f"(recipe={recipe}, dist={_round2(dist)})"
                            )
                            _push(2, desc, act)
                continue

            # Lab: science packs (up to insert_take_cap=50)
            if etype == "lab":
                for pack in SCIENCE_PACK_ITEMS:
                    have = inv.get(pack, 0)
                    if have > 0:
                        qty = min(have, self.insert_take_cap)
                        act = {
                            "cmd": "insert_item",
                            "unit_number": un,
                            "item": pack,
                            "count": qty,
                            "inventory_type": "input",
                        }
                        desc = f"insert_item {pack} x{qty} into {ename} #{un} (dist={_round2(dist)})"
                        _push(1, desc, act)
                continue

            # Non-delivery player container (wooden-chest / iron-chest): allow loading automation feed items
            if etype in ("container", "logistic-container") and un not in delivery_un_set:
                prio_chest = 2 if has_nearby_automation else 3
                for item_name in CHEST_AUTOMATION_ITEMS:
                    have = inv.get(item_name, 0)
                    if have > 0:
                        qty = min(have, self.insert_take_cap)
                        act = {
                            "cmd": "insert_item",
                            "unit_number": un,
                            "item": item_name,
                            "count": qty,
                            "inventory_type": "chest",
                        }
                        desc = f"insert_item {item_name} x{qty} into {ename} #{un} chest (dist={_round2(dist)})"
                        _push(prio_chest, desc, act)

        prioritized.sort(key=lambda item: (item[0], item[1]))
        for _prio, _seq, desc, act in prioritized:
            out.append((desc, act))

    def _collect_place_candidates(
        self,
        out: list[tuple[str, dict[str, Any]]],
        inv: dict[str, int],
        ax: float,
        ay: float,
        build_dist: float,
        nearby_resources: list[dict[str, Any]],
        *,
        live_entities: Sequence[Mapping[str, Any]] = (),
        nearby_water: Mapping[str, Any] | None = None,
        enabled_recipes: frozenset[str] = DEFAULT_STARTER_RECIPES,
    ) -> None:
        search_r = max(1, min(6, int(build_dist - 2.0)))
        secondary_drill_dirs: list[tuple[str, dict[str, Any]]] = []
        drills = [
            e
            for e in live_entities
            if str(e.get("type") or "") == "mining-drill"
            or str(e.get("name") or "") in MINING_DRILL_ITEMS
        ]
        furnaces = [
            e
            for e in live_entities
            if str(e.get("type") or "") == "furnace" or "furnace" in str(e.get("name") or "")
        ]
        pumps = [e for e in live_entities if str(e.get("name") or "") == "offshore-pump"]
        boilers = [e for e in live_entities if str(e.get("name") or "") == "boiler"]
        engines = [e for e in live_entities if str(e.get("name") or "") == "steam-engine"]
        poles = [e for e in live_entities if str(e.get("type") or "") == "electric-pole" or "electric-pole" in str(e.get("name") or "")]
        labs = [e for e in live_entities if str(e.get("name") or "") == "lab" or str(e.get("type") or "") == "lab"]
        assemblers = [e for e in live_entities if str(e.get("type") or "") == "assembling-machine" or "assembling-machine" in str(e.get("name") or "")]
        inserters = [e for e in live_entities if str(e.get("type") or "") == "inserter" or "inserter" in str(e.get("name") or "")]

        # Determine inland side away from shoreline pump for red-science automation cell geometry.
        _opposite_side = {"west": "east", "east": "west", "north": "south", "south": "north"}
        inland_side = _opposite_side.get(
            str(pumps[0].get("direction") or "").lower() if pumps else "", "east"
        )

        for item_name in sorted(inv.keys()):
            if inv[item_name] <= 0:
                continue
            if item_name == "offshore-pump":
                spots = (nearby_water or {}).get("shoreline_spots") or []
                for spot in spots:
                    if not isinstance(spot, Mapping) or "x" not in spot or "y" not in spot:
                        continue
                    sx, sy = float(spot["x"]), float(spot["y"])
                    sdir = str(spot.get("direction") or "north").lower()
                    sd = math.hypot(sx - ax, sy - ay)
                    if sd <= build_dist:
                        act_p = {
                            "cmd": "place_entity",
                            "item": "offshore-pump",
                            "x": _round2(sx),
                            "y": _round2(sy),
                            "direction": sdir,
                            "find_non_colliding": False,
                        }
                        obs_cnt = spot.get("inland_obstacles")
                        open_tag = ""
                        if spot.get("inland_open") is True:
                            open_tag = " [OPEN]"
                        elif isinstance(obs_cnt, (int, float)) and int(obs_cnt) > 0:
                            open_tag = f" [inland_trees={int(obs_cnt)}]"
                        desc_p = (
                            f"place_entity offshore-pump on shoreline facing {sdir}{open_tag} "
                            f"(x={_round2(sx)}, y={_round2(sy)}, dist={_round2(sd)})"
                        )
                        out.append((desc_p, act_p))
                continue
            if item_name in MINING_DRILL_ITEMS:
                # Mining drills must be placed on a hand/drill-mineable solid ore patch within build_dist.
                seen_res: set[str] = set()
                ordered_res = sorted(
                    nearby_resources,
                    key=lambda r: (float(r.get("distance", 1e9)), str(r.get("name", ""))),
                )
                for res in ordered_res:
                    rname = str(res.get("name", ""))
                    if not rname or rname in NON_HAND_MINEABLE_RESOURCES or rname in seen_res:
                        continue
                    near = res.get("nearest") or res.get("center")
                    if not isinstance(near, Mapping) or "x" not in near or "y" not in near:
                        continue
                    rx, ry = float(near["x"]), float(near["y"])
                    d = math.hypot(rx - ax, ry - ay)
                    if d <= max(1.0, build_dist - 1.0):
                        seen_res.add(rname)
                        act = {
                            "cmd": "place_entity",
                            "item": item_name,
                            "x": _round2(rx),
                            "y": _round2(ry),
                            "direction": "south",
                            "find_non_colliding": True,
                            "search_radius": search_r,
                        }
                        desc = (
                            f"place_entity {item_name} on {rname} facing south "
                            f"(x={_round2(rx)}, y={_round2(ry)}, dist={_round2(d)})"
                        )
                        out.append((desc, act))
                        # Also offer alternate cardinal orientations (east/west/north) as secondary choices
                        for alt_dir in ("east", "west", "north"):
                            alt_act = {
                                "cmd": "place_entity",
                                "item": item_name,
                                "x": _round2(rx),
                                "y": _round2(ry),
                                "direction": alt_dir,
                                "find_non_colliding": True,
                                "search_radius": search_r,
                            }
                            alt_desc = (
                                f"place_entity {item_name} on {rname} facing {alt_dir} "
                                f"(x={_round2(rx)}, y={_round2(ry)}, dist={_round2(d)})"
                            )
                            secondary_drill_dirs.append((alt_desc, alt_act))
            elif item_name in GENERAL_PLACEABLE_ITEMS:
                # If holding a furnace/chest and an existing drill within build_dist lacks an output target,
                # offer exact aligned placement at the drill's directional output center alongside general placement.
                if item_name in {"stone-furnace", "steel-furnace", "wooden-chest", "iron-chest", "steel-chest"}:
                    for drill in drills:
                        if drill.get("drop_target_unit_number") is not None:
                            continue
                        if any(is_drill_feeding_furnace(drill, f) for f in furnaces):
                            continue
                        dpos = drill.get("position")
                        if not isinstance(dpos, Mapping) or "x" not in dpos or "y" not in dpos:
                            continue
                        ddir = str(drill.get("direction") or "south").lower()
                        dname = str(drill.get("name") or "burner-mining-drill")
                        dun = drill.get("unit_number")
                        try:
                            fx, fy = adjacent_furnace_center(
                                float(dpos["x"]),
                                float(dpos["y"]),
                                ddir,
                                drill_name=dname,
                                furnace_name=item_name,
                            )
                        except ValueError:
                            continue
                        fdist = math.hypot(fx - ax, fy - ay)
                        if fdist <= build_dist:
                            act_adj = {
                                "cmd": "place_entity",
                                "item": item_name,
                                "x": _round2(fx),
                                "y": _round2(fy),
                                "direction": "north",
                                "find_non_colliding": False,
                            }
                            mt = drill.get("mining_target")
                            mt_tag = f" ({mt})" if mt else ""
                            desc_adj = (
                                f"place_entity {item_name} at {dname} #{dun}{mt_tag} {ddir} output "
                                f"(x={_round2(fx)}, y={_round2(fy)}, dist={_round2(fdist)})"
                            )
                            out.append((desc_adj, act_adj))
                elif item_name == "boiler" and pumps:
                    for pump in pumps[:2]:
                        ppos = pump.get("position")
                        if not isinstance(ppos, Mapping) or "x" not in ppos or "y" not in ppos:
                            continue
                        pdir = str(pump.get("direction") or "west").lower()
                        try:
                            layout = steam_power_layout(float(ppos["x"]), float(ppos["y"]), pdir)
                        except ValueError:
                            continue
                        bspec = layout["boiler"]
                        already_placed = any(
                            isinstance(b.get("position"), Mapping)
                            and math.hypot(
                                float(b["position"].get("x", 1e9)) - bspec["x"],
                                float(b["position"].get("y", 1e9)) - bspec["y"],
                            )
                            <= 1.5
                            for b in boilers
                        )
                        if already_placed:
                            continue
                        bdist = math.hypot(bspec["x"] - ax, bspec["y"] - ay)
                        if bdist <= build_dist:
                            out.append(
                                (
                                    f"place_entity boiler aligned to offshore-pump #{pump.get('unit_number')} "
                                    f"(x={bspec['x']}, y={bspec['y']}, dir={bspec['direction']}, dist={_round2(bdist)})",
                                    {
                                        "cmd": "place_entity",
                                        "item": "boiler",
                                        "x": bspec["x"],
                                        "y": bspec["y"],
                                        "direction": bspec["direction"],
                                        "find_non_colliding": False,
                                    },
                                )
                            )
                elif item_name == "steam-engine" and boilers:
                    for boiler in boilers[:2]:
                        bpos = boiler.get("position")
                        if not isinstance(bpos, Mapping) or "x" not in bpos or "y" not in bpos:
                            continue
                        bdir = str(boiler.get("direction") or "north").lower()
                        try:
                            ex, ey, edir = boiler_steam_engine_center(float(bpos["x"]), float(bpos["y"]), bdir)
                        except ValueError:
                            continue
                        already_placed = any(
                            isinstance(en.get("position"), Mapping)
                            and math.hypot(
                                float(en["position"].get("x", 1e9)) - ex,
                                float(en["position"].get("y", 1e9)) - ey,
                            )
                            <= 2.0
                            for en in engines
                        )
                        if already_placed:
                            continue
                        edist = math.hypot(ex - ax, ey - ay)
                        if edist <= build_dist:
                            b_fluids = boiler.get("fluids")
                            water_tag = ""
                            if isinstance(b_fluids, Mapping):
                                water_tag = " [HAS_WATER]" if "water" in b_fluids else " [NO_WATER]"
                            out.append(
                                (
                                    f"place_entity steam-engine aligned to boiler #{boiler.get('unit_number')}{water_tag} "
                                    f"(x={ex}, y={ey}, dir={edir}, dist={_round2(edist)})",
                                    {
                                        "cmd": "place_entity",
                                        "item": "steam-engine",
                                        "x": ex,
                                        "y": ey,
                                        "direction": edir,
                                        "find_non_colliding": False,
                                    },
                                )
                            )
                elif item_name == "pipe" and pumps:
                    for pump in pumps[:2]:
                        ppos = pump.get("position")
                        if not isinstance(ppos, Mapping) or "x" not in ppos or "y" not in ppos:
                            continue
                        pdir = str(pump.get("direction") or "west").lower()
                        try:
                            ox, oy = offshore_pump_output_tile(float(ppos["x"]), float(ppos["y"]), pdir)
                        except ValueError:
                            continue
                        odist = math.hypot(ox - ax, oy - ay)
                        if odist <= build_dist:
                            out.append(
                                (
                                    f"place_entity pipe at offshore-pump #{pump.get('unit_number')} water output "
                                    f"(x={ox}, y={oy}, dist={_round2(odist)})",
                                    {
                                        "cmd": "place_entity",
                                        "item": "pipe",
                                        "x": ox,
                                        "y": oy,
                                        "direction": "north",
                                        "find_non_colliding": False,
                                    },
                                )
                            )
                elif item_name == "small-electric-pole":
                    placed_pole_hint = False
                    # If an assembling-machine or inserter is unpowered, prioritize powering the automation cell
                    unpowered_auto = [
                        e
                        for e in (assemblers + inserters)
                        if str(e.get("status") or "") == "no_power"
                    ]
                    if unpowered_auto and labs:
                        # Power either the red-science cell or directly beside the nearest unpowered automation entity
                        first_unp = unpowered_auto[0]
                        fupos = first_unp.get("position") or {}
                        lpos = labs[0].get("position") or {}
                        pole_candidates: list[tuple[float, float]] = []
                        if "x" in lpos and "y" in lpos:
                            try:
                                pspec = red_science_auto_layout(
                                    float(lpos["x"]), float(lpos["y"]), side=inland_side
                                )["small-electric-pole"]
                                pole_candidates.append((float(pspec["x"]), float(pspec["y"])))
                            except ValueError:
                                pass
                        if "x" in fupos and "y" in fupos:
                            pole_candidates.append((_round2(float(fupos["x"])), _round2(float(fupos["y"]) + 2.0)))
                        for px_c, py_c in pole_candidates:
                            already_pole = any(
                                isinstance(p.get("position"), Mapping)
                                and math.hypot(
                                    float(p["position"].get("x", 1e9)) - px_c,
                                    float(p["position"].get("y", 1e9)) - py_c,
                                )
                                <= 1.2
                                for p in poles
                            )
                            if already_pole:
                                continue
                            pdist = math.hypot(px_c - ax, py_c - ay)
                            if pdist <= build_dist:
                                out.append(
                                    (
                                        f"place_entity small-electric-pole powering assembler/inserters "
                                        f"(x={px_c}, y={py_c}, dist={_round2(pdist)})",
                                        {
                                            "cmd": "place_entity",
                                            "item": "small-electric-pole",
                                            "x": px_c,
                                            "y": py_c,
                                            "direction": "north",
                                            "find_non_colliding": True,
                                            "search_radius": 3,
                                        },
                                    )
                                )
                                placed_pole_hint = True
                                break
                    if not placed_pole_hint and engines and labs:
                        eng_nets = {
                            en.get("electric_network_id")
                            for en in engines
                            if en.get("electric_network_id") is not None
                        }
                        lab_nets = {
                            lb.get("electric_network_id")
                            for lb in labs
                            if lb.get("electric_network_id") is not None
                        }
                        already_linked = bool(eng_nets and lab_nets and (eng_nets & lab_nets))
                        if not already_linked:
                            epos = engines[0].get("position") or {}
                            lpos = labs[0].get("position") or {}
                            if "x" in epos and "y" in epos and "x" in lpos and "y" in lpos:
                                mx = _round2((float(epos["x"]) + float(lpos["x"])) / 2.0)
                                my = _round2((float(epos["y"]) + float(lpos["y"])) / 2.0)
                                mdist = math.hypot(mx - ax, my - ay)
                                if mdist <= build_dist:
                                    out.append(
                                        (
                                            f"place_entity small-electric-pole connecting steam-engine and lab "
                                            f"(x={mx}, y={my}, dist={_round2(mdist)})",
                                            {
                                                "cmd": "place_entity",
                                                "item": "small-electric-pole",
                                                "x": mx,
                                                "y": my,
                                                "direction": "north",
                                                "find_non_colliding": True,
                                                "search_radius": 3,
                                            },
                                        )
                                    )
                                    placed_pole_hint = True
                    if not placed_pole_hint and pumps:
                        ppos = pumps[0].get("position") or {}
                        if "x" in ppos and "y" in ppos:
                            try:
                                pspec = steam_power_layout(
                                    float(ppos["x"]), float(ppos["y"]), str(pumps[0].get("direction") or "west")
                                )["small-electric-pole"]
                                pdist = math.hypot(pspec["x"] - ax, pspec["y"] - ay)
                                if pdist <= build_dist:
                                    out.append(
                                        (
                                            f"place_entity small-electric-pole in power layout "
                                            f"(x={pspec['x']}, y={pspec['y']}, dist={_round2(pdist)})",
                                            {
                                                "cmd": "place_entity",
                                                "item": "small-electric-pole",
                                                "x": pspec["x"],
                                                "y": pspec["y"],
                                                "direction": "north",
                                                "find_non_colliding": True,
                                                "search_radius": 3,
                                            },
                                        )
                                    )
                            except ValueError:
                                pass
                elif item_name == "assembling-machine-1" and labs:
                    lpos = labs[0].get("position") or {}
                    if "x" in lpos and "y" in lpos:
                        lx_f, ly_f = float(lpos["x"]), float(lpos["y"])

                        def _asm_occupied(tx: float, ty: float) -> bool:
                            return any(
                                isinstance(a.get("position"), Mapping)
                                and math.hypot(
                                    float(a["position"].get("x", 1e9)) - tx,
                                    float(a["position"].get("y", 1e9)) - ty,
                                )
                                <= 2.2
                                for a in assemblers
                            )

                        try:
                            aspec = red_science_auto_layout(lx_f, ly_f, side=inland_side)["assembling-machine-1"]
                            adist = math.hypot(aspec["x"] - ax, aspec["y"] - ay)
                            if adist <= build_dist and not _asm_occupied(aspec["x"], aspec["y"]):
                                out.append(
                                    (
                                        f"place_entity assembling-machine-1 in red-science cell near lab "
                                        f"(x={aspec['x']}, y={aspec['y']}, dist={_round2(adist)})",
                                        {
                                            "cmd": "place_entity",
                                            "item": "assembling-machine-1",
                                            "x": aspec["x"],
                                            "y": aspec["y"],
                                            "direction": "north",
                                            "find_non_colliding": False,
                                        },
                                    )
                                )
                        except ValueError:
                            pass

                        # For multi-assembler green-science cells (or when red-science slot is taken),
                        # offer unoccupied slots from green_science_auto_layout on perpendicular side of lab.
                        if assemblers or "logistic-science-pack" in enabled_recipes:
                            perp_side = "south" if inland_side in ("east", "west") else "east"
                            try:
                                glay = green_science_auto_layout(lx_f, ly_f, side=perp_side)
                                for gkey, glabel in (
                                    ("green_assembler", "green-science assembler near lab"),
                                    ("belt_assembler", "transport-belt intermediate assembler"),
                                    ("inserter_assembler", "inserter intermediate assembler"),
                                ):
                                    gspec = glay[gkey]
                                    if _asm_occupied(gspec["x"], gspec["y"]):
                                        continue
                                    gdist = math.hypot(gspec["x"] - ax, gspec["y"] - ay)
                                    if gdist <= build_dist:
                                        out.append(
                                            (
                                                f"place_entity assembling-machine-1 ({glabel}, "
                                                f"x={gspec['x']}, y={gspec['y']}, dist={_round2(gdist)})",
                                                {
                                                    "cmd": "place_entity",
                                                    "item": "assembling-machine-1",
                                                    "x": gspec["x"],
                                                    "y": gspec["y"],
                                                    "direction": "north",
                                                    "find_non_colliding": False,
                                                },
                                            )
                                        )
                                        break
                            except ValueError:
                                pass
                elif item_name in {"inserter", "burner-inserter"} and assemblers:
                    def _ins_occupied(tx: float, ty: float) -> bool:
                        return any(
                            isinstance(ins.get("position"), Mapping)
                            and math.hypot(
                                float(ins["position"].get("x", 1e9)) - tx,
                                float(ins["position"].get("y", 1e9)) - ty,
                            )
                            <= 0.8
                            for ins in inserters
                        )

                    # 1. Assembler -> Lab output inserters (for all nearby assemblers adjacent to lab)
                    for asm in assemblers[:4]:
                        apos = asm.get("position") or {}
                        if "x" not in apos or "y" not in apos:
                            continue
                        asm_x, asm_y = float(apos["x"]), float(apos["y"])
                        asm_un = asm.get("unit_number")
                        has_out_ins = any(
                            ins.get("pickup_target_unit_number") == asm_un
                            for ins in inserters
                        )
                        if labs and not has_out_ins:
                            lpos = labs[0].get("position") or {}
                            if "x" in lpos and "y" in lpos:
                                lx, ly = float(lpos["x"]), float(lpos["y"])
                                mx = _round2((asm_x + lx) / 2.0)
                                my = _round2((asm_y + ly) / 2.0)
                                if (
                                    math.hypot(mx - ax, my - ay) <= build_dist
                                    and math.hypot(asm_x - lx, asm_y - ly) <= 4.5
                                    and not _ins_occupied(mx, my)
                                ):
                                    idir = inserter_direction_for_transfer((asm_x, asm_y), (lx, ly))
                                    out.append(
                                        (
                                            f"place_entity {item_name} feeding lab from assembler #{asm_un} "
                                            f"(x={mx}, y={my}, dir={idir}, dist={_round2(math.hypot(mx - ax, my - ay))})",
                                            {
                                                "cmd": "place_entity",
                                                "item": item_name,
                                                "x": mx,
                                                "y": my,
                                                "direction": idir,
                                                "find_non_colliding": False,
                                            },
                                        )
                                    )

                    # 2. Direct assembler-to-assembler inserter (e.g. transport-belt/inserter -> logistic-science-pack)
                    if len(assemblers) >= 2:
                        for i_a, src_asm in enumerate(assemblers[:4]):
                            spos = src_asm.get("position") or {}
                            if "x" not in spos or "y" not in spos:
                                continue
                            sx_a, sy_a = float(spos["x"]), float(spos["y"])
                            srec = str(src_asm.get("recipe") or "")
                            for j_a, dst_asm in enumerate(assemblers[:4]):
                                if i_a == j_a:
                                    continue
                                dpos = dst_asm.get("position") or {}
                                if "x" not in dpos or "y" not in dpos:
                                    continue
                                dx_a, dy_a = float(dpos["x"]), float(dpos["y"])
                                drec = str(dst_asm.get("recipe") or "")
                                pair_dist = math.hypot(sx_a - dx_a, sy_a - dy_a)
                                if not (3.5 <= pair_dist <= 4.5):
                                    continue
                                if drec == "logistic-science-pack" and srec in ("transport-belt", "inserter", ""):
                                    mx = _round2((sx_a + dx_a) / 2.0)
                                    my = _round2((sy_a + dy_a) / 2.0)
                                    if math.hypot(mx - ax, my - ay) <= build_dist and not _ins_occupied(mx, my):
                                        idir = inserter_direction_for_transfer((sx_a, sy_a), (dx_a, dy_a))
                                        out.append(
                                            (
                                                f"place_entity {item_name} feeding assembler #{dst_asm.get('unit_number')} "
                                                f"from assembler #{src_asm.get('unit_number')} "
                                                f"(x={mx}, y={my}, dir={idir}, dist={_round2(math.hypot(mx - ax, my - ay))})",
                                                {
                                                    "cmd": "place_entity",
                                                    "item": item_name,
                                                    "x": mx,
                                                    "y": my,
                                                    "direction": idir,
                                                    "find_non_colliding": False,
                                                },
                                            )
                                        )

                    # 3. Red-science cell input inserter (chest -> assembler)
                    asm0 = assemblers[0]
                    asm0_un = asm0.get("unit_number")
                    has_in_ins = any(
                        ins.get("drop_target_unit_number") == asm0_un
                        for ins in inserters
                    )
                    if not has_in_ins and labs:
                        lpos = labs[0].get("position") or {}
                        if "x" in lpos and "y" in lpos:
                            try:
                                cell = red_science_auto_layout(
                                    float(lpos["x"]), float(lpos["y"]), side=inland_side
                                )
                                ispec = cell["input_inserter"]
                                idist = math.hypot(ispec["x"] - ax, ispec["y"] - ay)
                                if idist <= build_dist and not _ins_occupied(ispec["x"], ispec["y"]):
                                    out.append(
                                        (
                                            f"place_entity {item_name} feeding assembler #{asm0_un} from input side "
                                            f"(x={ispec['x']}, y={ispec['y']}, dir={ispec['direction']}, dist={_round2(idist)})",
                                            {
                                                "cmd": "place_entity",
                                                "item": item_name,
                                                "x": ispec["x"],
                                                "y": ispec["y"],
                                                "direction": ispec["direction"],
                                                "find_non_colliding": False,
                                            },
                                        )
                                    )
                            except ValueError:
                                pass
                elif item_name in {"wooden-chest", "iron-chest", "steel-chest"} and assemblers and labs:
                    lpos = labs[0].get("position") or {}
                    if "x" in lpos and "y" in lpos:
                        try:
                            cspec = red_science_auto_layout(
                                float(lpos["x"]), float(lpos["y"]), side=inland_side
                            )["input_chest"]
                            cdist = math.hypot(cspec["x"] - ax, cspec["y"] - ay)
                            if cdist <= build_dist:
                                out.append(
                                    (
                                        f"place_entity {item_name} at red-science input inserter pickup "
                                        f"(x={cspec['x']}, y={cspec['y']}, dist={_round2(cdist)})",
                                        {
                                            "cmd": "place_entity",
                                            "item": item_name,
                                            "x": cspec["x"],
                                            "y": cspec["y"],
                                            "direction": "north",
                                            "find_non_colliding": False,
                                        },
                                    )
                                )
                        except ValueError:
                            pass
                elif item_name == "lab":
                    if pumps:
                        ppos = pumps[0].get("position") or {}
                        if "x" in ppos and "y" in ppos:
                            try:
                                lspec = steam_power_layout(
                                    float(ppos["x"]), float(ppos["y"]), str(pumps[0].get("direction") or "west")
                                )["lab"]
                                ldist = math.hypot(lspec["x"] - ax, lspec["y"] - ay)
                                if ldist <= build_dist:
                                    out.append(
                                        (
                                            f"place_entity lab near steam power "
                                            f"(x={lspec['x']}, y={lspec['y']}, dist={_round2(ldist)})",
                                            {
                                                "cmd": "place_entity",
                                                "item": "lab",
                                                "x": lspec["x"],
                                                "y": lspec["y"],
                                                "direction": "north",
                                                "find_non_colliding": True,
                                                "search_radius": 4,
                                            },
                                        )
                                    )
                            except ValueError:
                                pass
                    elif poles:
                        ppos = poles[0].get("position") or {}
                        if "x" in ppos and "y" in ppos:
                            lx, ly = _round2(float(ppos["x"]) + 2.0), _round2(float(ppos["y"]))
                            ldist = math.hypot(lx - ax, ly - ay)
                            if ldist <= build_dist:
                                out.append(
                                    (
                                        f"place_entity lab within electric pole supply (x={lx}, y={ly}, dist={_round2(ldist)})",
                                        {
                                            "cmd": "place_entity",
                                            "item": "lab",
                                            "x": lx,
                                            "y": ly,
                                            "direction": "north",
                                            "find_non_colliding": True,
                                            "search_radius": 3,
                                        },
                                    )
                                )
                px = _round2(ax + 2.0)
                py = _round2(ay)
                act = {
                    "cmd": "place_entity",
                    "item": item_name,
                    "x": px,
                    "y": py,
                    "direction": "north",
                    "find_non_colliding": True,
                    "search_radius": search_r,
                }
                desc = f"place_entity {item_name} near agent (x={px}, y={py})"
                out.append((desc, act))

        out.extend(secondary_drill_dirs)

    def _collect_mine_candidates(
        self,
        out: list[tuple[str, dict[str, Any]]],
        nearby_resources: list[dict[str, Any]],
        scenario: Mapping[str, Any],
        inv: dict[str, int],
        *,
        surface: str = "",
        nearby_wood: Mapping[str, Any] | None = None,
        enabled_recipes: frozenset[str] = DEFAULT_STARTER_RECIPES,
        state: Mapping[str, Any] | None = None,
        live_entities: Sequence[Mapping[str, Any]] = (),
        nearby_water: Mapping[str, Any] | None = None,
        agent_pos: Mapping[str, Any] | None = None,
    ) -> None:
        # 0. Non-cheating natural obstacle clearing (trees / rocks) when blocking placement or shoreline power.
        clear_added = False
        lar = (state or {}).get("last_action_result")
        if (
            isinstance(lar, Mapping)
            and lar.get("action_type") == "place_entity"
            and lar.get("ok") is False
            and lar.get("reason") == "cannot_place_entity"
        ):
            details = lar.get("details") if isinstance(lar.get("details"), Mapping) else {}
            obs_list = details.get("blocking_obstacles")
            blockers = details.get("blocking_entities")
            has_nat_obs = bool(isinstance(obs_list, Sequence) and not isinstance(obs_list, (str, bytes)) and len(obs_list) > 0) or bool(
                isinstance(blockers, Sequence)
                and not isinstance(blockers, (str, bytes))
                and any(_is_natural_obstacle_tag(b) for b in blockers)
            )
            fpos = details.get("position")
            if has_nat_obs and isinstance(fpos, Mapping) and "x" in fpos and "y" in fpos:
                cx, cy = _round2(float(fpos["x"])), _round2(float(fpos["y"]))
                ent_lbl = str(details.get("entity") or "building")
                out.append(
                    (
                        f"clear_obstacles around blocked {ent_lbl} site (x={cx}, y={cy}, radius=4.5) to chop/mine trees/rocks",
                        {
                            "cmd": "clear_obstacles",
                            "x": cx,
                            "y": cy,
                            "radius": 4.5,
                            "max_count": 8,
                            "max_ticks": 2400,
                        },
                    )
                )
                clear_added = True

        # Shoreline / boiler-to-steam-engine tree clearing candidate when trees sit near shoreline power area.
        if not clear_added and nearby_wood is not None:
            wnear = nearby_wood.get("nearest")
            wdist = float(nearby_wood.get("distance", 1e9))
            boilers = [e for e in live_entities if str(e.get("name") or "") == "boiler"]
            pumps = [e for e in live_entities if str(e.get("name") or "") == "offshore-pump"]
            engines = [e for e in live_entities if str(e.get("name") or "") == "steam-engine"]
            if boilers and (not engines or inv.get("steam-engine", 0) > 0) and wdist <= 16.0:
                b0 = boilers[0]
                bpos = b0.get("position") or {}
                if "x" in bpos and "y" in bpos:
                    try:
                        ex, ey, _ = boiler_steam_engine_center(
                            float(bpos["x"]), float(bpos["y"]), str(b0.get("direction") or "north")
                        )
                        out.append(
                            (
                                f"clear_obstacles around steam-engine site by boiler #{b0.get('unit_number')} "
                                f"(x={ex}, y={ey}, radius=4.5)",
                                {
                                    "cmd": "clear_obstacles",
                                    "x": ex,
                                    "y": ey,
                                    "radius": 4.5,
                                    "max_count": 8,
                                    "max_ticks": 2400,
                                },
                            )
                        )
                        clear_added = True
                    except ValueError:
                        pass
            elif pumps and (not boilers or inv.get("boiler", 0) > 0) and wdist <= 16.0:
                p0 = pumps[0]
                ppos = p0.get("position") or {}
                if "x" in ppos and "y" in ppos:
                    try:
                        bspec = steam_power_layout(
                            float(ppos["x"]), float(ppos["y"]), str(p0.get("direction") or "west")
                        )["boiler"]
                        out.append(
                            (
                                f"clear_obstacles around shoreline boiler site by pump #{p0.get('unit_number')} "
                                f"(x={bspec['x']}, y={bspec['y']}, radius=4.5)",
                                {
                                    "cmd": "clear_obstacles",
                                    "x": bspec["x"],
                                    "y": bspec["y"],
                                    "radius": 4.5,
                                    "max_count": 8,
                                    "max_ticks": 2400,
                                },
                            )
                        )
                        clear_added = True
                    except ValueError:
                        pass
            elif nearby_water and (inv.get("offshore-pump", 0) > 0 or inv.get("boiler", 0) > 0 or inv.get("steam-engine", 0) > 0):
                spots = nearby_water.get("shoreline_spots") or []
                for spot in spots[:2]:
                    if isinstance(spot, Mapping) and int(spot.get("inland_obstacles") or 0) > 0 and "x" in spot and "y" in spot:
                        sx, sy = _round2(float(spot["x"])), _round2(float(spot["y"]))
                        if isinstance(agent_pos, Mapping) and math.hypot(sx - float(agent_pos.get("x", 0.0)), sy - float(agent_pos.get("y", 0.0))) <= 18.0:
                            out.append(
                                (
                                    f"clear_obstacles around shoreline trees (x={sx}, y={sy}, radius=5.0)",
                                    {
                                        "cmd": "clear_obstacles",
                                        "x": sx,
                                        "y": sy,
                                        "radius": 5.0,
                                        "max_count": 8,
                                        "max_ticks": 2400,
                                    },
                                )
                            )
                            clear_added = True
                            break
            elif isinstance(wnear, Mapping) and "x" in wnear and "y" in wnear and wdist <= 10.0 and any(
                inv.get(k, 0) > 0
                for k in ("boiler", "steam-engine", "assembling-machine-1", "lab", "stone-furnace")
            ):
                wx, wy = _round2(float(wnear["x"])), _round2(float(wnear["y"]))
                out.append(
                    (
                        f"clear_obstacles around nearby trees for building space (x={wx}, y={wy}, radius=4.0)",
                        {
                            "cmd": "clear_obstacles",
                            "x": wx,
                            "y": wy,
                            "radius": 4.0,
                            "max_count": 6,
                            "max_ticks": 1800,
                        },
                    )
                )
                clear_added = True

        required_map = scenario.get("required") or {}
        delivered_map = scenario.get("delivered") or {}
        visible_entries: list[tuple[str, float]] = []
        seen_names: set[str] = set()
        ordered = sorted(
            nearby_resources,
            key=lambda r: (float(r.get("distance", 1e9)), str(r.get("name", ""))),
        )
        for res in ordered:
            rname = str(res.get("name", ""))
            if not rname or rname in seen_names or rname in NON_HAND_MINEABLE_RESOURCES:
                continue
            seen_names.add(rname)
            dist = _round2(float(res.get("distance", 0.0)))
            visible_entries.append((rname, dist))

        def _mine_ticks(cnt: int) -> int:
            return max(1800, cnt * 120 + 1200)

        # Pass 1: primary batch size (default 5, or smaller exact scenario shortfall) for each visible resource.
        for rname, dist in visible_entries:
            count = self.mine_batch_size
            if rname in required_map:
                rem = max(0, int(required_map[rname]) - int(delivered_map.get(rname, 0)) - inv.get(rname, 0))
                if 0 < rem < count:
                    count = rem
            act = {
                "cmd": "mine_nearest",
                "resource_name": rname,
                "count": count,
                "max_ticks": _mine_ticks(count),
            }
            desc = f"mine_nearest {rname} x{count} (dist={dist})"
            out.append((desc, act))

        # Expose legal tree chopping for wood (1 tree = 4 wood) when trees exist.
        if (
            nearby_wood is not None
            and "wood" not in seen_names
            and ("small-electric-pole" in enabled_recipes or "wooden-chest" in enabled_recipes or inv.get("wood", 0) < 4)
        ):
            wdist = _round2(float(nearby_wood.get("distance", 0.0)))
            out.append(
                (
                    f"mine_nearest wood x4 from nearest tree (dist={wdist})",
                    {
                        "cmd": "mine_nearest",
                        "resource_name": "wood",
                        "count": 4,
                        "max_ticks": 1800,
                    },
                )
            )

        # Pass 2 & 3: player-equivalent bulk mining batches (e.g. x25, then x15) ordered cleanly so both
        # small and bulk options stay in budget without exploding the candidate list.
        extra_batches = [b for b in self.mine_batch_sizes if b != self.mine_batch_size]
        # Prefer largest bulk batch first (e.g. 25) then medium (15) so tight budgets still expose small+bulk.
        extra_batches_ordered = sorted(extra_batches, reverse=True)
        for batch in extra_batches_ordered:
            for rname, dist in visible_entries:
                if rname in required_map:
                    rem = max(0, int(required_map[rname]) - int(delivered_map.get(rname, 0)) - inv.get(rname, 0))
                    if rem <= self.mine_batch_size:
                        continue
                act = {
                    "cmd": "mine_nearest",
                    "resource_name": rname,
                    "count": batch,
                    "max_ticks": _mine_ticks(batch),
                }
                desc = f"mine_nearest {rname} x{batch} bulk (dist={dist})"
                out.append((desc, act))

        # `mine_nearest` supports search_radius=160 while `obs.lua` scans radius=96 by default.
        # On Nauvis freeplay (when resources exist), expose core starter ores for extended search.
        if (
            nearby_resources
            and surface in ("", "nauvis")
            and scenario.get("level_name") in (None, "freeplay")
        ):
            missing_core = [c for c in ("coal", "iron-ore", "stone", "copper-ore") if c not in seen_names]
            for core_res in missing_core:
                seen_names.add(core_res)
                act = {
                    "cmd": "mine_nearest",
                    "resource_name": core_res,
                    "count": self.mine_batch_size,
                    "max_ticks": _mine_ticks(self.mine_batch_size),
                }
                desc = f"mine_nearest {core_res} x{self.mine_batch_size} (extended search<=160t)"
                out.append((desc, act))
            if extra_batches_ordered:
                top_bulk = extra_batches_ordered[0]
                for core_res in missing_core:
                    act = {
                        "cmd": "mine_nearest",
                        "resource_name": core_res,
                        "count": top_bulk,
                        "max_ticks": _mine_ticks(top_bulk),
                    }
                    desc = f"mine_nearest {core_res} x{top_bulk} bulk (extended search<=160t)"
                    out.append((desc, act))

    _CRAFT_PRIORITY: tuple[str, ...] = (
        "logistic-science-pack",
        "automation-science-pack",
        "assembling-machine-1",
        "lab",
        "offshore-pump",
        "boiler",
        "steam-engine",
        "small-electric-pole",
        "inserter",
        "transport-belt",
        "burner-mining-drill",
        "stone-furnace",
        "electronic-circuit",
        "copper-cable",
        "iron-gear-wheel",
        "pipe",
        "wooden-chest",
        "iron-chest",
        "burner-inserter",
    )

    def _collect_craft_candidates(
        self,
        out: list[tuple[str, dict[str, Any]]],
        inv: dict[str, int],
        enabled_recipes: frozenset[str],
    ) -> None:
        if not inv:
            return
        max_cap = max(self.craft_batch_sizes) if self.craft_batch_sizes else 10
        priority_rank = {name: idx for idx, name in enumerate(self._CRAFT_PRIORITY)}
        ordered_recipes = sorted(
            HAND_CRAFT_RECIPES.keys(),
            key=lambda r: (priority_rank.get(r, len(priority_rank)), r),
        )
        secondary: list[tuple[str, dict[str, Any]]] = []
        for recipe_name in ordered_recipes:
            if recipe_name not in enabled_recipes:
                continue
            max_cnt = max_craftable_count(recipe_name, inv, enabled_recipes, cap=max_cap)
            if max_cnt <= 0:
                continue
            # Always keep x1 available so the agent can craft exact counts without over-consuming plates.
            out.append(
                (
                    f"craft {recipe_name} x1 (max_craftable={max_cnt})",
                    {
                        "cmd": "craft",
                        "recipe": recipe_name,
                        "count": 1,
                        "max_ticks": 1800,
                    },
                )
            )
            if recipe_name in BULK_CRAFT_RECIPES:
                eligible_bulk = [b for b in sorted(self.craft_batch_sizes, reverse=True) if b > 1 and max_cnt >= b]
                if eligible_bulk:
                    top_b = eligible_bulk[0]
                    top_entry = (
                        f"craft {recipe_name} x{top_b} bulk (max_craftable={max_cnt})",
                        {
                            "cmd": "craft",
                            "recipe": recipe_name,
                            "count": top_b,
                            "max_ticks": max(1800, top_b * 600),
                        },
                    )
                    if recipe_name in PRIMARY_BULK_CRAFT_RECIPES:
                        out.append(top_entry)
                    else:
                        secondary.append(top_entry)
                    for mid_b in eligible_bulk[1:]:
                        secondary.append(
                            (
                                f"craft {recipe_name} x{mid_b} bulk (max_craftable={max_cnt})",
                                {
                                    "cmd": "craft",
                                    "recipe": recipe_name,
                                    "count": mid_b,
                                    "max_ticks": max(1800, mid_b * 600),
                                },
                            )
                        )
        out.extend(secondary)

    @staticmethod
    def _entity_walk_purpose(
        entity: Mapping[str, Any],
        inv: dict[str, int],
        enabled_recipes: frozenset[str],
    ) -> str | None:
        """Describe actionable reason to walk back to an out-of-reach machine."""
        ename = str(entity.get("name", "entity"))
        etype = str(entity.get("type", ""))
        status = str(entity.get("status") or "")
        invs = entity.get("inventories") or {}
        held_fuels = [f for f in FUEL_ITEMS if inv.get(f, 0) > 0]

        if etype == "furnace" or "furnace" in ename:
            parts: list[str] = []
            out_inv = invs.get("output") or {}
            out_items = sorted(k for k, v in out_inv.items() if int(v) > 0)
            if out_items:
                parts.append(f"take {'/'.join(out_items)}")

            fuel_total = sum(int(v) for v in (invs.get("fuel") or {}).values())
            src_inv = invs.get("input") or {}
            src_total = sum(int(v) for v in src_inv.values())
            existing_inputs = {k for k, v in src_inv.items() if int(v) > 0}

            insert_items: list[str] = []
            if (status == "no_fuel" or fuel_total == 0) and held_fuels:
                insert_items.append(held_fuels[0])
            if status in ("no_ingredients", "no_fuel", "") or src_total == 0:
                for ore in SMELTABLE_ITEMS:
                    if ore == "iron-plate" and "steel-plate" not in enabled_recipes:
                        continue
                    if inv.get(ore, 0) > 0 and (not existing_inputs or ore in existing_inputs):
                        insert_items.append(ore)
                        if len(insert_items) >= 3:
                            break
            if insert_items:
                parts.append(f"insert {'/'.join(insert_items)}")
            return "; ".join(parts) if parts else None

        if "burner" in ename or etype in ("boiler", "mining-drill"):
            parts: list[str] = []
            fuel_total = sum(int(v) for v in (invs.get("fuel") or {}).values())
            burner_j = float(entity.get("burner_fuel_j") or 0.0)
            if (status == "no_fuel" or (fuel_total == 0 and burner_j <= 0.0)) and held_fuels:
                parts.append(f"insert {held_fuels[0]} fuel")
            if (
                (etype == "mining-drill" or ename in MINING_DRILL_ITEMS)
                and entity.get("drop_target_unit_number") is None
                and inv.get("stone-furnace", 0) > 0
            ):
                parts.append("place stone-furnace at output")
            if etype == "boiler" and inv.get("steam-engine", 0) > 0:
                parts.append("place steam-engine at steam output")
            return "; ".join(parts) if parts else None
        if ename == "offshore-pump" and inv.get("boiler", 0) > 0:
            return "place boiler at water output"
        if ename == "steam-engine" and (inv.get("small-electric-pole", 0) > 0 or inv.get("lab", 0) > 0):
            return "connect power/lab"
        if etype == "lab" or ename == "lab":
            parts_lab: list[str] = []
            held_packs = [p for p in SCIENCE_PACK_ITEMS if inv.get(p, 0) > 0]
            if held_packs:
                parts_lab.append(f"insert {'/'.join(held_packs)}")
            if inv.get("assembling-machine-1", 0) > 0 or inv.get("inserter", 0) > 0:
                parts_lab.append("place red-science automation")
            return "; ".join(parts_lab) if parts_lab else None
        if etype == "assembling-machine" or "assembling-machine" in ename:
            parts_asm: list[str] = []
            if not entity.get("recipe"):
                parts_asm.append("set_recipe")
            else:
                rname = str(entity.get("recipe"))
                if rname in HAND_CRAFT_RECIPES:
                    ings, _ = HAND_CRAFT_RECIPES[rname]
                    held_ings = [k for k in sorted(ings.keys()) if inv.get(k, 0) > 0]
                    if held_ings:
                        parts_asm.append(f"insert {'/'.join(held_ings)}")
            if inv.get("inserter", 0) > 0 or inv.get("wooden-chest", 0) > 0 or inv.get("small-electric-pole", 0) > 0:
                parts_asm.append("connect inserter/power")
            return "; ".join(parts_asm) if parts_asm else None
        return None

    def _collect_walk_candidates(
        self,
        out: list[tuple[str, dict[str, Any]]],
        entities: list[dict[str, Any]],
        delivery_un_set: set[int],
        nearby_resources: list[dict[str, Any]],
        inv: dict[str, int],
        reach: float,
        build_dist: float,
        *,
        scenario: Mapping[str, Any] | None = None,
        enabled_recipes: frozenset[str] = DEFAULT_STARTER_RECIPES,
        agent_pos: Mapping[str, Any] | None = None,
        ai_coords: Mapping[str, Mapping[str, Any]] | None = None,
        nearby_water: Mapping[str, Any] | None = None,
    ) -> None:
        sc = scenario or {}
        required_map = sc.get("required") or {}
        delivered_map = sc.get("delivered") or {}

        # 1. Nearest out-of-reach delivery chest
        for e in entities:
            un = int(e["unit_number"])
            dist = float(e.get("distance", 0.0))
            pos = e.get("position")
            if un in delivery_un_set and dist > reach - 1.0 and isinstance(pos, Mapping):
                tx, ty = _round2(float(pos["x"])), _round2(float(pos["y"]))
                act = {
                    "cmd": "walk_to",
                    "x": tx,
                    "y": ty,
                    "radius": 5.0,
                    "max_ticks": 1800,
                }
                held_required = [
                    item_name
                    for item_name in sorted(required_map.keys())
                    if inv.get(item_name, 0) > 0
                    and int(required_map[item_name]) > int(delivered_map.get(item_name, 0))
                ]
                if held_required:
                    desc = (
                        f"walk_to: Walk back to delivery chest #{un} to deliver {'/'.join(held_required)} "
                        f"(x={tx}, y={ty}, dist={_round2(dist)})"
                    )
                else:
                    desc = f"walk_to delivery chest #{un} (x={tx}, y={ty}, dist={_round2(dist)})"
                out.append((desc, act))
                break

        # 2. Out-of-reach non-delivery entities (prioritize machines with actionable fuel/ore/output needs)
        out_of_reach_machines: list[tuple[int, float, int, str, dict[str, Any]]] = []
        for e in entities:
            un = int(e["unit_number"])
            dist = float(e.get("distance", 0.0))
            pos = e.get("position")
            if un not in delivery_un_set and dist > reach - 1.0 and isinstance(pos, Mapping):
                tx, ty = _round2(float(pos["x"])), _round2(float(pos["y"]))
                ename = str(e.get("name", "entity"))
                status = str(e.get("status") or "")
                purpose = self._entity_walk_purpose(e, inv, enabled_recipes)
                walk_max_ticks = max(1800, min(3600, int(dist * 20)))
                act = {
                    "cmd": "walk_to",
                    "x": tx,
                    "y": ty,
                    "radius": 4.0,
                    "max_ticks": walk_max_ticks,
                }
                if purpose:
                    desc = (
                        f"walk_to: Walk back to {ename} #{un} to {purpose} "
                        f"(status={status or 'unknown'}, x={tx}, y={ty}, dist={_round2(dist)})"
                    )
                    prio = 0
                else:
                    desc = f"walk_to {ename} #{un} (x={tx}, y={ty}, dist={_round2(dist)})"
                    prio = 1
                out_of_reach_machines.append((prio, dist, un, desc, act))

        out_of_reach_machines.sort(key=lambda item: (item[0], item[1], item[2]))
        seen_names: set[str] = set()
        added_machines = 0
        for prio, _ent_dist, _un, desc, act in out_of_reach_machines:
            # Include up to 2 actionable machine walk targets (e.g. furnace + drill), or 1 generic fallback
            if added_machines >= 2 or (added_machines >= 1 and prio > 0):
                break
            tag = desc.split("#", 1)[0]
            if tag in seen_names:
                continue
            seen_names.add(tag)
            out.append((desc, act))
            added_machines += 1

        # 2b. If holding a stone-furnace and standing directly on a nearby drill's output tile,
        # offer a short step-aside walk so the character doesn't block exact placement.
        if inv.get("stone-furnace", 0) > 0 and isinstance(agent_pos, Mapping):
            ax = float(agent_pos.get("x", 0.0))
            ay = float(agent_pos.get("y", 0.0))
            for e in entities:
                if str(e.get("type") or "") != "mining-drill" and str(e.get("name") or "") not in MINING_DRILL_ITEMS:
                    continue
                if e.get("drop_target_unit_number") is not None:
                    continue
                dpos = e.get("position")
                if not isinstance(dpos, Mapping) or "x" not in dpos or "y" not in dpos:
                    continue
                ddir = str(e.get("direction") or "south").lower()
                dname = str(e.get("name") or "burner-mining-drill")
                try:
                    fx, fy = adjacent_furnace_center(
                        float(dpos["x"]), float(dpos["y"]), ddir, drill_name=dname, furnace_name="stone-furnace"
                    )
                except ValueError:
                    continue
                if abs(ax - fx) < 1.6 and abs(ay - fy) < 1.6:
                    sx = _round2(fx + (3.0 if ddir in ("north", "south") else 0.0))
                    sy = _round2(fy + (3.0 if ddir in ("east", "west") else 0.0))
                    act = {
                        "cmd": "walk_to",
                        "x": sx,
                        "y": sy,
                        "radius": 1.0,
                        "max_ticks": 600,
                    }
                    desc = (
                        f"walk_to: Step aside from {dname} #{e.get('unit_number')} {ddir} output tile "
                        f"to clear furnace placement (x={sx}, y={sy})"
                    )
                    out.append((desc, act))
                    break

        # 3. If carrying a mining drill and ore patches are outside build_dist, offer walk_to patch
        carried_drills = [d for d in sorted(MINING_DRILL_ITEMS) if inv.get(d, 0) > 0]
        if carried_drills:
            drill_label = carried_drills[0]
            added_patches = 0
            seen_res: set[str] = set()
            for res in sorted(nearby_resources, key=lambda r: float(r.get("distance", 1e9))):
                rname = str(res.get("name", ""))
                dist = float(res.get("distance", 0.0))
                near = res.get("nearest") or res.get("center")
                if (
                    rname
                    and rname not in seen_res
                    and rname not in NON_HAND_MINEABLE_RESOURCES
                    and dist > max(1.0, build_dist - 1.5)
                    and isinstance(near, Mapping)
                    and "x" in near
                    and "y" in near
                ):
                    seen_res.add(rname)
                    tx, ty = _round2(float(near["x"])), _round2(float(near["y"]))
                    walk_max_ticks = max(1800, min(3600, int(dist * 20)))
                    act = {
                        "cmd": "walk_to",
                        "x": tx,
                        "y": ty,
                        "radius": 3.0,
                        "max_ticks": walk_max_ticks,
                    }
                    desc = (
                        f"walk_to: Walk to {rname} patch to place {drill_label} "
                        f"(x={tx}, y={ty}, dist={_round2(dist)})"
                    )
                    out.append((desc, act))
                    added_patches += 1
                    if added_patches >= 4:
                        break

        # 3b. If carrying steam-power water entities and nearest shoreline spot is outside build_dist,
        # offer walk_to shoreline (always for offshore-pump; also for boiler/steam-engine when no pump is nearby).
        has_nearby_pump = any(str(e.get("name") or "") == "offshore-pump" for e in entities)
        carrying_pump = inv.get("offshore-pump", 0) > 0
        carrying_steam_without_pump = (not has_nearby_pump) and (
            inv.get("boiler", 0) > 0 or inv.get("steam-engine", 0) > 0
        )
        if (carrying_pump or carrying_steam_without_pump) and nearby_water:
            spots = nearby_water.get("shoreline_spots") or []
            target_spot = spots[0] if spots and isinstance(spots[0], Mapping) else nearby_water.get("nearest")
            if isinstance(target_spot, Mapping) and "x" in target_spot and "y" in target_spot:
                tx, ty = _round2(float(target_spot["x"])), _round2(float(target_spot["y"]))
                wdist = (
                    _round2(
                        math.hypot(
                            tx - float(agent_pos.get("x", 0.0)),
                            ty - float(agent_pos.get("y", 0.0)),
                        )
                    )
                    if isinstance(agent_pos, Mapping)
                    else _round2(float(nearby_water.get("distance", 0.0)))
                )
                if wdist > max(1.0, build_dist - 1.5):
                    walk_max_ticks = max(1800, min(3600, int(wdist * 20)))
                    purpose_w = "place offshore-pump" if carrying_pump else "build steam power by water"
                    out.append(
                        (
                            f"walk_to: Walk to water shoreline to {purpose_w} (x={tx}, y={ty}, dist={wdist})",
                            {
                                "cmd": "walk_to",
                                "x": tx,
                                "y": ty,
                                "radius": 3.0,
                                "max_ticks": walk_max_ticks,
                            },
                        )
                    )

        # 4. AI-authored coordinates from `AIWorkspace` (`coords.json`, never auto-collected)
        if ai_coords and isinstance(agent_pos, Mapping):
            ai_targets: list[tuple[float, str, dict[str, Any], float, float]] = []
            for label, entry in ai_coords.items():
                if not isinstance(entry, Mapping) or "x" not in entry or "y" not in entry:
                    continue
                try:
                    tx = _round2(float(entry["x"]))
                    ty = _round2(float(entry["y"]))
                except (TypeError, ValueError):
                    continue
                dist = _round2(
                    math.hypot(
                        tx - float(agent_pos.get("x", 0.0)),
                        ty - float(agent_pos.get("y", 0.0)),
                    )
                )
                if dist <= max(1.0, reach - 1.0):
                    continue
                ai_targets.append((dist, str(label), dict(entry), tx, ty))
            ai_targets.sort(key=lambda item: (item[0], item[1]))
            added_ai = 0
            for dist, label, entry, tx, ty in ai_targets:
                if added_ai >= 4:
                    break
                kind = str(entry.get("kind") or "point")
                note_part = f" - {entry['note']}" if entry.get("note") else ""
                walk_max_ticks = max(1800, min(3600, int(dist * 20)))
                act = {
                    "cmd": "walk_to",
                    "x": tx,
                    "y": ty,
                    "radius": 4.0,
                    "max_ticks": walk_max_ticks,
                }
                desc = (
                    f"walk_to: Walk to AI coord '{label}' ({kind}{note_part}, "
                    f"x={tx}, y={ty}, dist={dist})"
                )
                out.append((desc, act))
                added_ai += 1

    def _collect_configure_candidates(
        self,
        out: list[tuple[str, dict[str, Any]]],
        entities: list[dict[str, Any]],
        reach: float,
        enabled_recipes: frozenset[str],
        state: Mapping[str, Any],
    ) -> None:
        for e in entities:
            dist = float(e.get("distance", 1e9))
            if dist > reach:
                continue
            if e.get("type") == "assembling-machine" and not e.get("recipe"):
                un = int(e["unit_number"])
                added_r = 0
                for rname in ASSEMBLER_DEFAULT_RECIPES:
                    if rname in enabled_recipes:
                        act = {"cmd": "set_recipe", "unit_number": un, "recipe": rname}
                        desc = f"set_recipe {rname} on {e.get('name', 'assembler')} #{un}"
                        out.append((desc, act))
                        added_r += 1
                        if added_r >= 6:
                            break

        research = state.get("research") or {}
        avail_techs = state.get("available_technologies")
        if research.get("current") is None and isinstance(avail_techs, Sequence):
            for tech in avail_techs[:5]:
                if isinstance(tech, str) and tech:
                    act = {"cmd": "start_research", "tech_name": tech}
                    desc = f"start_research {tech}"
                    out.append((desc, act))

    def _collect_wait_candidates(
        self,
        out: list[tuple[str, dict[str, Any]]],
        entities: list[dict[str, Any]],
        delivery_chests: list[dict[str, Any]],
    ) -> None:
        any_working = any(e.get("status") == "working" for e in entities)
        any_delivery_contents = any(bool(c.get("contents")) for c in delivery_chests)
        heavy_working = any(
            e.get("status") == "working"
            and (
                sum(int(v) for v in ((e.get("inventories") or {}).get("input") or {}).values()) >= 5
                or str(e.get("type") or "") in ("mining-drill", "lab", "assembling-machine")
            )
            for e in entities
        )
        lab_researching_bulk = any(
            e.get("status") == "working"
            and str(e.get("type") or "") == "lab"
            and sum(int(v) for v in ((e.get("inventories") or {}).get("input") or {}).values()) >= 3
            for e in entities
        )

        lab_researching_long = any(
            e.get("status") == "working"
            and str(e.get("type") or "") == "lab"
            and sum(int(v) for v in ((e.get("inventories") or {}).get("input") or {}).values()) >= 10
            for e in entities
        )

        if any_working:
            ticks = self.wait_working_ticks
            out.append(
                (
                    f"wait_ticks {ticks} (entities working: allow smelting/production to progress)",
                    {"cmd": "wait_ticks", "ticks": ticks},
                )
            )
            if lab_researching_long and ticks < 3600:
                out.append(
                    (
                        "wait_ticks 3600 (long lab research batch: ~60s)",
                        {"cmd": "wait_ticks", "ticks": 3600},
                    )
                )
            elif lab_researching_bulk and ticks < 1800:
                out.append(
                    (
                        "wait_ticks 1800 (bulk lab research progress: ~30s)",
                        {"cmd": "wait_ticks", "ticks": 1800},
                    )
                )
            elif heavy_working and ticks < 1200:
                out.append(
                    (
                        "wait_ticks 1200 (bulk smelting/mining/assembly/research batch: ~20s)",
                        {"cmd": "wait_ticks", "ticks": 1200},
                    )
                )
        if any_delivery_contents:
            ticks = self.wait_idle_ticks
            out.append(
                (
                    f"wait_ticks {ticks} (allow delivery chest pickup)",
                    {"cmd": "wait_ticks", "ticks": ticks},
                )
            )
        if not out:
            ticks = self.wait_idle_ticks
            out.append(
                (
                    f"wait_ticks {ticks} (advance simulation / observe)",
                    {"cmd": "wait_ticks", "ticks": ticks},
                )
            )

    def _select_budgeted(
        self,
        buckets: dict[str, list[tuple[str, dict[str, Any]]]],
        excluded_keys: set[str],
        *,
        blocked_place_coords: set[tuple[str, float, float]] | None = None,
    ) -> list[tuple[str, str, dict[str, Any]]]:
        """Select up to `max_candidates` via deterministic round-robin across categories."""
        seen_actions: set[str] = set()
        filtered: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        fallback_excluded: list[tuple[str, str, dict[str, Any]]] = []
        blocked = blocked_place_coords or set()

        for cat in self._CATEGORY_ORDER:
            items: list[tuple[str, dict[str, Any]]] = []
            for desc, act in buckets[cat]:
                ckey = _canonical_action_key(act)
                if ckey in seen_actions:
                    continue
                seen_actions.add(ckey)
                is_blocked_place = False
                if (
                    blocked
                    and act.get("cmd") == "place_entity"
                    and "item" in act
                    and "x" in act
                    and "y" in act
                ):
                    pkey = (str(act["item"]), round(float(act["x"]), 1), round(float(act["y"]), 1))
                    is_blocked_place = pkey in blocked
                if ckey in excluded_keys or is_blocked_place:
                    fallback_excluded.append((cat, desc, act))
                else:
                    items.append((desc, act))
            filtered[cat] = items

        # Always reserve at least 1 slot for `wait` when available.
        reserved_wait: list[tuple[str, str, dict[str, Any]]] = []
        if filtered["wait"]:
            w_desc, w_act = filtered["wait"].pop(0)
            reserved_wait.append(("wait", w_desc, w_act))

        non_wait_budget = max(0, self.max_candidates - len(reserved_wait))
        chosen: list[tuple[str, str, dict[str, Any]]] = []

        # Deterministic round-robin across categories so no single category crowds out others.
        cursors = {cat: 0 for cat in self._CATEGORY_ORDER}
        while len(chosen) < non_wait_budget:
            progressed = False
            for cat in self._CATEGORY_ORDER:
                if len(chosen) >= non_wait_budget:
                    break
                items = filtered[cat]
                idx = cursors[cat]
                if idx < len(items):
                    desc, act = items[idx]
                    cursors[cat] = idx + 1
                    chosen.append((cat, desc, act))
                    progressed = True
            if not progressed:
                break

        chosen.extend(reserved_wait)

        # If everything was excluded, fall back to excluded actions so CandidateSet is never empty.
        if not chosen and fallback_excluded:
            chosen.append(fallback_excluded[0])
        if not chosen:
            chosen.append(
                (
                    "wait",
                    f"wait_ticks {self.wait_idle_ticks} (fallback)",
                    {"cmd": "wait_ticks", "ticks": self.wait_idle_ticks},
                )
            )
        return chosen[: self.max_candidates]
