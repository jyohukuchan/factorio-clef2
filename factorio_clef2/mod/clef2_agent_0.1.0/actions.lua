-- Clef-2 Factorio 2.1.25 Agent Mod: Non-Cheating Action Primitives & on_tick State Machine
local obs = require("obs")

local actions = {}

local WALK_DIRS = {
  defines.direction.east,
  defines.direction.southeast,
  defines.direction.south,
  defines.direction.southwest,
  defines.direction.west,
  defines.direction.northwest,
  defines.direction.north,
  defines.direction.northeast
}

-- Deterministic obstacle avoidance offsets (in steps of 45 deg around WALK_DIRS).
local AVOID_OFFSETS = {0, 1, -1, 2, -2, 3, -3, 4}

local function dist_xy(a, b)
  local dx = b.x - a.x
  local dy = b.y - a.y
  return math.sqrt(dx * dx + dy * dy)
end

local function angle_to_walk_dir_index(dx, dy)
  -- Factorio coordinates: +x = east (0), +y = south (+pi/2), -x = west (pi), -y = north (-pi/2)
  local angle = math.atan2(dy, dx)
  local octant = math.floor((angle / (math.pi / 4)) + 0.5)
  local idx = (octant % 8) + 1
  return idx
end

local function parse_direction(dir_param)
  if dir_param == nil then
    return defines.direction.north
  end
  if type(dir_param) == "string" then
    local key = string.lower(dir_param)
    if defines.direction[key] ~= nil then
      return defines.direction[key]
    end
    return nil
  end
  if type(dir_param) == "number" then
    local n = math.floor(dir_param)
    if n == dir_param and obs.DIR_NAMES[n] ~= nil then
      return n
    end
    return nil
  end
  return nil
end

local function stop_character_motion(char)
  if char and char.valid then
    char.walking_state = {walking = false}
    char.mining_state = {mining = false}
    pcall(function() char.clear_selected_entity() end)
  end
end

local function find_entity_by_unit_number(surface, unit_number)
  if not unit_number then return nil end
  local un = tonumber(unit_number)
  if not un then return nil end
  local ent = game.get_entity_by_unit_number(un)
  if ent and ent.valid and ent.surface == surface then return ent end
  -- In 2.1 not every prototype (including stone-furnace) is globally indexed.
  -- Restrict fallback to the observable area, even for a bogus unit number.
  for _, e in ipairs(surface.find_entities_filtered{position = storage.character.position, radius = 512}) do
    if e.valid and e.unit_number == un then return e end
  end
end

local function first_mine_product_name(entity)
  local props = entity.prototype.mineable_properties
  if not entity.minable_flag or not props.minable or props.required_fluid then return nil end
  local p = props.products and props.products[1]
  if p and p.type == "item" and prototypes.item[p.name] then return p.name end
end

local function accessible(char, target)
  return target and target.valid and target ~= char and target.type ~= "character"
    and (target.force == char.force or (target.name == "red-chest" and script.level.level_name == "supply"))
end

local NON_OBSTRUCTING_MINING_TYPES = {
  ["resource"] = true,
  ["character"] = true,
  ["corpse"] = true,
  ["smoke-with-trigger"] = true,
  ["fire"] = true,
  ["particle-source"] = true,
  ["beam"] = true,
  ["flying-text"] = true,
  ["deconstructible-tile-proxy"] = true,
  ["highlight-box"] = true,
  ["speech-bubble"] = true,
  ["sticker"] = true,
}

local function tile_pos_key(pos)
  return string.format("%.2f:%.2f", pos.x, pos.y)
end

local function is_resource_tile_obstructed(surface, res_entity, char)
  if not res_entity or not res_entity.valid or res_entity.type ~= "resource" then
    return false
  end
  local p = res_entity.position
  local pad = 0.35
  local overlapping = surface.find_entities_filtered{
    area = {{p.x - pad, p.y - pad}, {p.x + pad, p.y + pad}}
  }
  for _, other in ipairs(overlapping) do
    if other and other.valid and other ~= res_entity and other ~= char
      and not NON_OBSTRUCTING_MINING_TYPES[other.type]
    then
      return true
    end
  end
  local at_point = surface.find_entities_filtered{position = p}
  for _, other in ipairs(at_point) do
    if other and other.valid and other ~= res_entity and other ~= char
      and not NON_OBSTRUCTING_MINING_TYPES[other.type]
    then
      return true
    end
  end
  return false
end

local function find_nearest_mineable(surface, origin, resource_name, radius, char, exclude_keys)
  local candidates = {}
  if resource_name == "wood" then
    candidates = surface.find_entities_filtered{
      position = origin,
      radius = radius,
      type = "tree"
    }
  else
    candidates = surface.find_entities_filtered{
      position = origin,
      radius = radius,
      type = "resource",
      name = resource_name
    }
  end

  local ranked = {}
  for _, e in ipairs(candidates) do
    if e.valid and e.minable_flag then
      local p = e.position
      local key = tile_pos_key(p)
      if not (exclude_keys and exclude_keys[key]) then
        local dx = p.x - origin.x
        local dy = p.y - origin.y
        ranked[#ranked + 1] = {
          entity = e,
          d2 = dx * dx + dy * dy,
          x = p.x,
          y = p.y,
          key = key
        }
      end
    end
  end

  table.sort(ranked, function(a, b)
    if a.d2 ~= b.d2 then return a.d2 < b.d2 end
    if a.x ~= b.x then return a.x < b.x end
    return a.y < b.y
  end)

  for _, item in ipairs(ranked) do
    local e = item.entity
    if e.valid and e.minable_flag then
      if resource_name == "wood" or not is_resource_tile_obstructed(surface, e, char) then
        return e
      end
    end
  end
  return nil
end

local function step_walk_towards(char, target_pos, walk_state)
  local pos = char.position
  local dx = target_pos.x - pos.x
  local dy = target_pos.y - pos.y
  local base_idx = angle_to_walk_dir_index(dx, dy)

  -- Stuck detection & deterministic steering
  local ticks_since_check = game.tick - (walk_state.last_check_tick or game.tick)
  if ticks_since_check >= 15 then
    local moved = dist_xy(walk_state.last_check_pos or pos, pos)
    walk_state.last_check_tick = game.tick
    walk_state.last_check_pos = {x = pos.x, y = pos.y}
    if moved < 0.25 then
      walk_state.stuck_count = (walk_state.stuck_count or 0) + 1
      walk_state.avoid_step = ((walk_state.avoid_step or 1) % #AVOID_OFFSETS) + 1
      walk_state.avoid_until_tick = game.tick + 25
    else
      walk_state.stuck_count = 0
      if game.tick >= (walk_state.avoid_until_tick or 0) then
        walk_state.avoid_step = 1
      end
    end
  end

  local offset = 0
  if (walk_state.avoid_until_tick or 0) > game.tick then
    offset = AVOID_OFFSETS[walk_state.avoid_step or 1] or 0
  end
  local dir_idx = ((base_idx - 1 + offset) % 8) + 1
  char.walking_state = {
    walking = true,
    direction = WALK_DIRS[dir_idx]
  }
end

local function cancel_craft(char)
  -- This NPC starts crafting only with an empty queue. Cancel the final recipes
  -- first so Factorio also refunds their queued prerequisite ingredients.
  while char.crafting_queue_size > 0 do
    local size = char.crafting_queue_size
    local entry = char.crafting_queue[size]
    char.cancel_crafting{index = entry.index, count = entry.count}
    if char.crafting_queue_size >= size then error("craft cancellation made no progress") end
  end
end

local function finish_action(ok, status, reason, details, immediate)
  local act = storage.action
  local char = storage.character
  storage.action = nil
  local cleaned, err = pcall(function()
    stop_character_motion(char)
    if not ok and act and act.type == "craft" and char and char.valid then cancel_craft(char) end
  end)
  if not cleaned then
    log("clef2_agent cleanup: " .. tostring(err))
    ok, status, reason = false, "failed", "cleanup_failed"
  end
  -- on_tick runs before the current tick is committed. RCON sees the next tick.
  local finished = game.tick + (immediate and 0 or 1)
  local started = act and act.started_tick or game.tick
  storage.last_action_result = {
    ok = ok,
    action_type = act and act.type or "unknown",
    action_id = act and act.id,
    status = status,
    reason = reason,
    started_tick = started,
    finished_tick = finished,
    elapsed_ticks = finished - started,
    details = details
  }

  if storage.config.pause_when_idle and #game.connected_players == 0 then
    game.tick_paused = true
  end
end

local function record_instant_result(action_type, ok, status, reason, details)
  storage.last_action_result = {
    ok = ok,
    action_type = action_type,
    status = status,
    reason = reason,
    started_tick = game.tick,
    finished_tick = game.tick,
    elapsed_ticks = 0,
    details = details
  }
  return {
    ok = ok,
    accepted = ok,
    started_tick = game.tick,
    finished_tick = game.tick,
    elapsed_ticks = 0,
    busy = false,
    tick = game.tick,
    action_type = action_type,
    status = status,
    reason = reason,
    details = details
  }
end

local function begin_async_action(act)
  storage.sequence = (storage.sequence or 0) + 1
  act.id = storage.sequence
  act.started_tick = game.tick
  storage.action = act
  if game.tick_paused then
    game.tick_paused = false
  end
  return {
    ok = true,
    accepted = true,
    busy = true,
    tick = game.tick,
    action_type = act.type,
    action_id = act.id,
    status = "started"
  }
end

function actions.fail_current(reason)
  finish_action(false, "failed", reason, {})
end

function actions.stop_action(expected_id)
  local prev = storage.action
  if expected_id and (not prev or prev.id ~= expected_id) then
    return {ok = false, error = "action_changed", busy = prev ~= nil, tick = game.tick}
  end
  if prev then
    finish_action(false, "stopped", "cancelled_by_request", {}, true)
    if storage.last_action_result.reason == "cleanup_failed" then
      return {ok = false, error = "cleanup_failed", busy = false, tick = game.tick}
    end
  end
  return {
    ok = true, busy = false, tick = game.tick, status = "stopped",
    cancelled_action = prev and prev.type or nil, action_id = prev and prev.id
  }
end

-- === Synchronous (instant within-reach) actions ===

local STEP_ASIDE_DIRS = {
  {1, 0}, {-1, 0}, {0, 1}, {0, -1},
  {1, 1}, {1, -1}, {-1, 1}, {-1, -1}
}

local function entity_rotated_collision_box(proto, pos, dir)
  local cb = proto.collision_box
  local x1 = cb.left_top.x
  local y1 = cb.left_top.y
  local x2 = cb.right_bottom.x
  local y2 = cb.right_bottom.y
  if dir == defines.direction.east or dir == defines.direction.west then
    x1, y1, x2, y2 = y1, x1, y2, x2
  end
  return pos.x + x1, pos.y + y1, pos.x + x2, pos.y + y2
end

local function boxes_overlap(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2)
  return ax1 < bx2 and ax2 > bx1 and ay1 < by2 and ay2 > by1
end

local function is_natural_minable_obstacle(entity)
  if not entity or not entity.valid then return false end
  if entity.type ~= "tree" and entity.type ~= "simple-entity" then return false end
  if entity.force ~= game.forces.neutral then return false end
  local props = entity.prototype.mineable_properties
  if not entity.minable_flag or not props or not props.minable or props.required_fluid then
    return false
  end
  return true
end

local function find_nearest_obstacle_in_area(surface, center, radius, origin, exclude_keys)
  local found = surface.find_entities_filtered{
    position = center,
    radius = radius,
    type = {"tree", "simple-entity"}
  }
  local best = nil
  local best_d2 = math.huge
  for _, e in ipairs(found) do
    if is_natural_minable_obstacle(e) then
      local p = e.position
      local key = tile_pos_key(p)
      if not (exclude_keys and exclude_keys[key]) then
        local dx = p.x - origin.x
        local dy = p.y - origin.y
        local d2 = dx * dx + dy * dy
        if d2 < best_d2 then
          best_d2 = d2
          best = e
        end
      end
    end
  end
  return best, #found
end

local function collect_place_blockers(surface, req_pos, place_proto, dir)
  local blockers = {}
  local obstacles = {}
  local search_opts
  if place_proto then
    local ex1, ey1, ex2, ey2 = entity_rotated_collision_box(place_proto, req_pos, dir)
    local pad = 0.65
    search_opts = {area = {{ex1 - pad, ey1 - pad}, {ex2 + pad, ey2 + pad}}}
  else
    search_opts = {position = req_pos, radius = 2.5}
  end
  local ok_blk, found_blk = pcall(function()
    return surface.find_entities_filtered(search_opts)
  end)
  if ok_blk and found_blk then
    for _, be in ipairs(found_blk) do
      if be.valid and be.type ~= "resource" then
        if #blockers < 6 then
          local tag = be.name
          if be.unit_number then
            tag = tag .. "#" .. tostring(be.unit_number)
          end
          blockers[#blockers + 1] = tag
        end
        if is_natural_minable_obstacle(be) and #obstacles < 6 then
          obstacles[#obstacles + 1] = {
            name = be.name,
            type = be.type,
            position = {x = obs.round2(be.position.x), y = obs.round2(be.position.y)}
          }
        end
      end
    end
  end
  local tile_name = nil
  local ok_t, tile = pcall(function()
    return surface.get_tile(math.floor(req_pos.x), math.floor(req_pos.y))
  end)
  if ok_t and tile and tile.valid then
    tile_name = tile.name
  end
  return blockers, tile_name, obstacles
end

local function is_blocked_only_by_character(surface, char, place_proto, req_pos, dir)
  -- 1. Ghost placement ignores the character while still rejecting other buildings & invalid tiles.
  local ok_ghost = surface.can_place_entity{
    name = place_proto.name,
    position = req_pos,
    direction = dir,
    force = char.force,
    build_check_type = defines.build_check_type.manual_ghost
  }
  if not ok_ghost then
    return false
  end

  local ex1, ey1, ex2, ey2 = entity_rotated_collision_box(place_proto, req_pos, dir)
  local cbb = char.bounding_box
  -- 2. Character must actually overlap (or touch within grid-snap margin) the target footprint.
  local snap_pad = 0.55
  if not boxes_overlap(
    ex1 - snap_pad, ey1 - snap_pad, ex2 + snap_pad, ey2 + snap_pad,
    cbb.left_top.x, cbb.left_top.y, cbb.right_bottom.x, cbb.right_bottom.y
  ) then
    return false
  end

  -- 3. Reject if any non-character solid obstacle (e.g. tree, rock, other structure) overlaps the interior.
  local shrink = 0.05
  local sx1 = math.min(ex1 + shrink, (ex1 + ex2) * 0.5)
  local sy1 = math.min(ey1 + shrink, (ey1 + ey2) * 0.5)
  local sx2 = math.max(ex2 - shrink, (ex1 + ex2) * 0.5)
  local sy2 = math.max(ey2 - shrink, (ey1 + ey2) * 0.5)
  local overlapping = surface.find_entities_filtered{
    area = {{sx1, sy1}, {sx2, sy2}}
  }
  for _, other in ipairs(overlapping) do
    if other and other.valid and other ~= char and not NON_OBSTRUCTING_MINING_TYPES[other.type] then
      return false
    end
  end
  return true
end

local function find_step_aside_target(surface, char, place_proto, req_pos, dir)
  local ex1, ey1, ex2, ey2 = entity_rotated_collision_box(place_proto, req_pos, dir)
  local clear_pad = 0.65
  local cp = char.position
  local best_pos = nil
  local best_d2 = math.huge

  for _, r in ipairs({1.0, 1.5, 2.0, 2.5, 3.0}) do
    for _, dvec in ipairs(STEP_ASIDE_DIRS) do
      local norm = (dvec[1] ~= 0 and dvec[2] ~= 0) and 0.70710678 or 1.0
      local tx = cp.x + dvec[1] * norm * r
      local ty = cp.y + dvec[2] * norm * r
      local cand = {x = tx, y = ty}
      local outside_entity = not (
        tx >= ex1 - clear_pad and tx <= ex2 + clear_pad
        and ty >= ey1 - clear_pad and ty <= ey2 + clear_pad
      )
      if outside_entity and dist_xy(cand, req_pos) <= char.build_distance - 0.35 then
        local walkable = surface.can_place_entity{
          name = "character",
          position = cand,
          force = char.force
        }
        if walkable then
          local d2 = (tx - cp.x) * (tx - cp.x) + (ty - cp.y) * (ty - cp.y)
          if d2 < best_d2 then
            best_d2 = d2
            best_pos = cand
          end
        end
      end
    end
    if best_pos then
      return best_pos
    end
  end
  return nil
end

local function execute_place_now(char, item_name, entity_name, final_pos, dir, extra_details)
  local surface = char.surface
  local inv = char.get_main_inventory()
  if not inv or inv.get_item_count(item_name) < 1 then
    return false, "missing_item_in_inventory", {
      item = item_name,
      have = inv and inv.get_item_count(item_name) or 0
    }
  end

  local dist = dist_xy(char.position, final_pos)
  if dist > char.build_distance then
    return false, "out_of_reach", {
      distance = obs.round2(dist),
      build_distance = char.build_distance,
      position = {x = obs.round2(final_pos.x), y = obs.round2(final_pos.y)}
    }
  end

  local stack = inv.find_item_stack(item_name)
  if not stack or not stack.valid_for_read then
    return false, "inventory_remove_failed", {item = item_name}
  end

  -- Leave the original stack intact until the engine has both placed and
  -- snapped the entity. A rounded position may cross the build-distance edge.
  local health = stack.health
  local built, created = pcall(function() return surface.create_entity{
    name = entity_name,
    quality = stack.quality.name,
    position = final_pos,
    direction = dir,
    force = char.force,
    raise_built = true
  } end)
  if not built or not created or not created.valid then
    return false, "create_entity_failed", {
      entity = entity_name,
      position = {x = obs.round2(final_pos.x), y = obs.round2(final_pos.y)}
    }
  end

  if dist_xy(char.position, created.position) > char.build_distance then
    created.destroy{raise_destroy = true}
    return false, "out_of_reach", {}
  end
  stack.count = stack.count - 1
  if health < 1 and created.health then created.health = created.max_health * health end

  local details = {
    unit_number = created.unit_number,
    name = created.name,
    position = {x = obs.round2(created.position.x), y = obs.round2(created.position.y)},
    direction = obs.DIR_NAMES[created.direction] or tostring(created.direction)
  }
  if extra_details then
    for k, v in pairs(extra_details) do
      details[k] = v
    end
  end
  if created.type == "mining-drill" or created.type == "inserter" then
    local ok_dp, dp = pcall(function() return created.drop_position end)
    if ok_dp and dp and dp.x ~= nil and dp.y ~= nil then
      details.drop_position = {x = obs.round2(dp.x), y = obs.round2(dp.y)}
    end
  end
  if created.type == "inserter" then
    local ok_pp, pp = pcall(function() return created.pickup_position end)
    if ok_pp and pp and pp.x ~= nil and pp.y ~= nil then
      details.pickup_position = {x = obs.round2(pp.x), y = obs.round2(pp.y)}
    end
  end
  if created.type == "mining-drill" then
    local ok_mt, mt = pcall(function() return created.mining_target end)
    if ok_mt and mt and mt.valid and mt.name then
      details.mining_target = mt.name
    end
  end
  return true, nil, details
end

function actions.place_entity(char, params)
  local item_name = params.item or params.name
  if not item_name or not prototypes.item[item_name] then
    return record_instant_result("place_entity", false, "failed", "unknown_item", {item = item_name})
  end
  local item_proto = prototypes.item[item_name]
  local place_proto = item_proto.place_result
  if not place_proto then
    return record_instant_result("place_entity", false, "failed", "item_not_placeable", {item = item_name})
  end

  local dir = parse_direction(params.direction)
  if dir == nil then
    return record_instant_result("place_entity", false, "failed", "invalid_direction", {direction = params.direction})
  end

  local x = tonumber(params.x)
  local y = tonumber(params.y)
  if x == nil or y == nil then
    return record_instant_result("place_entity", false, "failed", "missing_coordinates", {})
  end

  local inv = char.get_main_inventory()
  if not inv or inv.get_item_count(item_name) < 1 then
    return record_instant_result("place_entity", false, "failed", "missing_item_in_inventory", {
      item = item_name,
      have = inv and inv.get_item_count(item_name) or 0
    })
  end

  local surface = char.surface
  local entity_name = place_proto.name
  local req_pos = {x = x, y = y}
  local final_pos = req_pos
  local find_nc = params.find_non_colliding
  if find_nc == nil then find_nc = true end
  local avoid_self = params.avoid_self_collision
  if avoid_self == nil then avoid_self = true end
  local search_radius = tonumber(params.search_radius) or 8

  local can_place = surface.can_place_entity{
    name = entity_name,
    position = final_pos,
    direction = dir,
    force = char.force,
    build_check_type = defines.build_check_type.manual
  }

  -- Non-cheating self-collision step-aside: if ONLY the player character overlaps
  -- the exact requested footprint (no other structures/trees/invalid tiles), walk 1-2 tiles
  -- off the footprint via on_tick walking and place at the requested coordinate.
  if (not can_place) and avoid_self and (not find_nc)
    and dist_xy(char.position, req_pos) <= char.build_distance
    and is_blocked_only_by_character(surface, char, place_proto, req_pos, dir)
  then
    local step_pos = find_step_aside_target(surface, char, place_proto, req_pos, dir)
    if step_pos then
      return begin_async_action({
        type = "place_entity",
        item_name = item_name,
        entity_name = entity_name,
        req_pos = req_pos,
        dir = dir,
        step_pos = step_pos,
        start_pos = {x = char.position.x, y = char.position.y},
        max_ticks = 120,
        walk_state = {
          last_check_tick = game.tick,
          last_check_pos = {x = char.position.x, y = char.position.y},
          stuck_count = 0,
          avoid_step = 1,
          avoid_until_tick = 0
        }
      })
    end
  end

  if not can_place and find_nc then
    local alt = surface.find_non_colliding_position(entity_name, req_pos, search_radius, 0.5, true)
    if alt and dist_xy(char.position, alt) <= char.build_distance and surface.can_place_entity{
      name = entity_name,
      position = alt,
      direction = dir,
      force = char.force,
      build_check_type = defines.build_check_type.manual
    } then
      final_pos = alt
      can_place = true
    end
  end

  if (not can_place) and avoid_self and find_nc
    and dist_xy(char.position, req_pos) <= char.build_distance
    and is_blocked_only_by_character(surface, char, place_proto, req_pos, dir)
  then
    local step_pos = find_step_aside_target(surface, char, place_proto, req_pos, dir)
    if step_pos then
      return begin_async_action({
        type = "place_entity",
        item_name = item_name,
        entity_name = entity_name,
        req_pos = req_pos,
        dir = dir,
        step_pos = step_pos,
        start_pos = {x = char.position.x, y = char.position.y},
        max_ticks = 120,
        walk_state = {
          last_check_tick = game.tick,
          last_check_pos = {x = char.position.x, y = char.position.y},
          stuck_count = 0,
          avoid_step = 1,
          avoid_until_tick = 0
        }
      })
    end
  end

  if not can_place then
    local blockers, tile_name, obstacles = collect_place_blockers(surface, req_pos, place_proto, dir)
    local fail_details = {
      entity = entity_name,
      position = {x = obs.round2(req_pos.x), y = obs.round2(req_pos.y)},
      direction = obs.DIR_NAMES[dir] or tostring(dir),
      blocking_entities = blockers,
      tile = tile_name
    }
    if #obstacles > 0 then
      fail_details.blocking_obstacles = obstacles
    end
    return record_instant_result("place_entity", false, "failed", "cannot_place_entity", fail_details)
  end

  local ok_p, reason_p, details_p = execute_place_now(char, item_name, entity_name, final_pos, dir, nil)
  if ok_p then
    return record_instant_result("place_entity", true, "completed", nil, details_p)
  end
  return record_instant_result("place_entity", false, "failed", reason_p, details_p)
end

local INV_CRAFTER_INPUT = defines.inventory.crafter_input
  or defines.inventory.furnace_source
  or defines.inventory.assembling_machine_input
local INV_CRAFTER_OUTPUT = defines.inventory.crafter_output
  or defines.inventory.furnace_result
  or defines.inventory.assembling_machine_output

local function safe_get_inv(target, inv_id)
  if not inv_id then return nil end
  return target.get_inventory(inv_id)
end

local function select_target_inventory(target, inv_type, item_name, mode)
  local etype = target.type
  local chest = etype == "container" or etype == "logistic-container"
  if mode == "insert" and (inv_type == "output" or inv_type == "result") then return nil end
  if inv_type == "fuel" then
    return target.get_fuel_inventory(), "fuel"
  elseif inv_type == "chest" then
    if not chest then return nil end
    return safe_get_inv(target, defines.inventory.chest), "chest"
  elseif inv_type == "input" or inv_type == "source" then
    if etype == "furnace" or etype == "assembling-machine" then
      return safe_get_inv(target, INV_CRAFTER_INPUT), "crafter_input"
    elseif etype == "lab" then
      return safe_get_inv(target, defines.inventory.lab_input), "lab_input"
    elseif etype == "ammo-turret" then
      return safe_get_inv(target, defines.inventory.turret_ammo), "turret_ammo"
    elseif chest then
      return safe_get_inv(target, defines.inventory.chest), "chest"
    end
  elseif inv_type == "output" or inv_type == "result" then
    if etype == "furnace" or etype == "assembling-machine" then
      return safe_get_inv(target, INV_CRAFTER_OUTPUT), "crafter_output"
    elseif chest then
      return safe_get_inv(target, defines.inventory.chest), "chest"
    end
  end

  if inv_type ~= "auto" then return nil end
  -- Auto mode
  if mode == "insert" then
    local proto = prototypes.item[item_name]
    local is_fuel = proto and proto.fuel_value and proto.fuel_value > 0
    local fuel_inv = target.get_fuel_inventory()
    if is_fuel and fuel_inv and fuel_inv.can_insert{name = item_name, count = 1} then
      return fuel_inv, "fuel"
    end
    if etype == "furnace" or etype == "assembling-machine" then
      return safe_get_inv(target, INV_CRAFTER_INPUT), "crafter_input"
    elseif etype == "lab" then
      return safe_get_inv(target, defines.inventory.lab_input), "lab_input"
    elseif etype == "ammo-turret" then
      return safe_get_inv(target, defines.inventory.turret_ammo), "turret_ammo"
    elseif etype == "container" or etype == "logistic-container" then
      return safe_get_inv(target, defines.inventory.chest), "chest"
    elseif fuel_inv then
      return fuel_inv, "fuel"
    end
    return nil, "none"
  else
    -- Auto take: prioritize output -> chest -> input -> fuel, choosing first containing item_name
    local candidates = {}
    if etype == "furnace" or etype == "assembling-machine" then
      candidates = {
        {safe_get_inv(target, INV_CRAFTER_OUTPUT), "crafter_output"},
        {safe_get_inv(target, INV_CRAFTER_INPUT), "crafter_input"},
        {target.get_fuel_inventory(), "fuel"}
      }
    elseif etype == "container" or etype == "logistic-container" then
      candidates = {
        {safe_get_inv(target, defines.inventory.chest), "chest"}
      }
    elseif etype == "lab" then
      candidates = {
        {safe_get_inv(target, defines.inventory.lab_input), "lab_input"}
      }
    else
      candidates = {
        {target.get_output_inventory(), "output"},
        {target.get_fuel_inventory(), "fuel"}
      }
    end
    for _, pair in ipairs(candidates) do
      local inv, label = pair[1], pair[2]
      if inv and inv.valid and inv.get_item_count(item_name) > 0 then
        return inv, label
      end
    end
    if #candidates > 0 then
      return candidates[1][1], candidates[1][2]
    end
    return nil, "none"
  end
end

-- Move actual stacks, preserving quality, health, spoilage and item metadata.
-- Copy only the requested portion into a temporary stack for partial transfers.
local function transfer(source, dest, name, count)
  local moved = 0
  for index = 1, #source do
    local stack = source[index]
    if stack.valid_for_read and stack.name == name then
      local amount = math.min(stack.count, count - moved)
      local inserted
      if amount == stack.count then
        inserted = dest.insert(stack)
      else
        local tmp = game.create_inventory(1)
        local ok, result = pcall(function()
          tmp[1].set_stack(stack)
          tmp[1].count = amount
          return dest.insert(tmp[1])
        end)
        tmp.destroy()
        if not ok then error(result) end
        inserted = result
      end
      if inserted > 0 then
        stack.count = stack.count - inserted
        moved = moved + inserted
        if moved >= count then break end
      end
    end
  end
  return moved
end

function actions.insert_item(char, params)
  local un = tonumber(params.unit_number)
  local item_name = params.item
  local count = math.floor(tonumber(params.count) or 0)
  local inv_type = params.inventory_type or "auto"

  if not item_name or not prototypes.item[item_name] then
    return record_instant_result("insert_item", false, "failed", "unknown_item", {item = item_name})
  end
  if count <= 0 then
    return record_instant_result("insert_item", false, "failed", "invalid_count", {count = count})
  end

  local target = find_entity_by_unit_number(char.surface, un)
  if not accessible(char, target) then
    return record_instant_result("insert_item", false, "failed", "entity_not_found", {unit_number = un})
  end
  if not char.can_reach_entity(target) then
    return record_instant_result("insert_item", false, "failed", "out_of_reach", {
      unit_number = un,
      distance = obs.round2(dist_xy(char.position, target.position)),
      reach_distance = char.reach_distance
    })
  end

  local char_inv = char.get_main_inventory()
  local have = char_inv.get_item_count(item_name)
  if have <= 0 then
    return record_instant_result("insert_item", false, "failed", "missing_item_in_inventory", {
      item = item_name,
      have = 0
    })
  end

  local dest_inv, label = select_target_inventory(target, inv_type, item_name, "insert")
  if not dest_inv or not dest_inv.valid then
    return record_instant_result("insert_item", false, "failed", "inventory_not_available", {
      unit_number = un,
      inventory_type = inv_type
    })
  end

  local to_move = math.min(count, have)
  local inserted = transfer(char_inv, dest_inv, item_name, to_move)
  if inserted > 0 then
    return record_instant_result("insert_item", true, "completed", nil, {
      unit_number = un,
      item = item_name,
      inserted = inserted,
      requested = count,
      inventory_used = label
    })
  end

  return record_instant_result("insert_item", false, "failed", "destination_cannot_accept_item", {
    unit_number = un,
    item = item_name,
    inventory_used = label
  })
end

function actions.take_item(char, params)
  local un = tonumber(params.unit_number)
  local item_name = params.item
  local count = math.floor(tonumber(params.count) or 0)
  local inv_type = params.inventory_type or "auto"

  if not item_name or not prototypes.item[item_name] then
    return record_instant_result("take_item", false, "failed", "unknown_item", {item = item_name})
  end
  if count <= 0 then
    return record_instant_result("take_item", false, "failed", "invalid_count", {count = count})
  end

  local target = find_entity_by_unit_number(char.surface, un)
  if not accessible(char, target) then
    return record_instant_result("take_item", false, "failed", "entity_not_found", {unit_number = un})
  end
  if not char.can_reach_entity(target) then
    return record_instant_result("take_item", false, "failed", "out_of_reach", {
      unit_number = un,
      distance = obs.round2(dist_xy(char.position, target.position)),
      reach_distance = char.reach_distance
    })
  end

  local src_inv, label = select_target_inventory(target, inv_type, item_name, "take")
  if not src_inv or not src_inv.valid then
    return record_instant_result("take_item", false, "failed", "inventory_not_available", {
      unit_number = un,
      inventory_type = inv_type
    })
  end

  local avail = src_inv.get_item_count(item_name)
  if avail <= 0 then
    return record_instant_result("take_item", false, "failed", "item_not_in_entity", {
      unit_number = un,
      item = item_name,
      inventory_used = label
    })
  end

  local char_inv = char.get_main_inventory()
  local to_move = math.min(count, avail)
  local taken = transfer(src_inv, char_inv, item_name, to_move)
  if taken > 0 then
    return record_instant_result("take_item", true, "completed", nil, {
      unit_number = un,
      item = item_name,
      taken = taken,
      requested = count,
      inventory_used = label
    })
  end

  return record_instant_result("take_item", false, "failed", "character_inventory_full", {
    unit_number = un,
    item = item_name
  })
end

function actions.set_recipe(char, params)
  local un = tonumber(params.unit_number)
  local recipe_name = params.recipe

  local target = find_entity_by_unit_number(char.surface, un)
  if not accessible(char, target) then
    return record_instant_result("set_recipe", false, "failed", "entity_not_found", {unit_number = un})
  end
  if not char.can_reach_entity(target) then
    return record_instant_result("set_recipe", false, "failed", "out_of_reach", {
      unit_number = un,
      distance = obs.round2(dist_xy(char.position, target.position)),
      reach_distance = char.reach_distance
    })
  end

  if target.type ~= "assembling-machine" or target.prototype.fixed_recipe then
    return record_instant_result("set_recipe", false, "failed", "set_recipe_unsupported", {})
  end
  if recipe_name ~= nil and recipe_name ~= "" then
    local r = char.force.recipes[recipe_name]
    if not r then
      return record_instant_result("set_recipe", false, "failed", "unknown_recipe", {recipe = recipe_name})
    end
    if not r.enabled then
      return record_instant_result("set_recipe", false, "failed", "recipe_not_unlocked", {recipe = recipe_name})
    end
    local compatible = false
    for _, category in pairs(r.categories) do
      if target.prototype.crafting_categories[category] then compatible = true end
    end
    if not compatible then
      return record_instant_result("set_recipe", false, "failed", "incompatible_recipe", {})
    end
  else
    recipe_name = nil
  end

  local ok, returned = pcall(function()
    return target.set_recipe(recipe_name)
  end)
  if not ok then
    return record_instant_result("set_recipe", false, "failed", "set_recipe_unsupported", {
      unit_number = un,
      entity = target.name,
      error = tostring(returned)
    })
  end

  -- Return any ejected ingredients to character inventory (never lose items).
  if type(returned) == "table" then
    local char_inv = char.get_main_inventory()
    for _, stack in ipairs(returned) do
      local rest = stack.count - char_inv.insert(stack)
      if rest > 0 then
        char.surface.spill_item_stack{position = char.position, enable_looted = true,
          stack = {name = stack.name, quality = stack.quality, count = rest}}
      end
    end
  end
  local selected = target.get_recipe()
  if (selected and selected.name or nil) ~= recipe_name then
    return record_instant_result("set_recipe", false, "failed", "incompatible_recipe", {})
  end

  return record_instant_result("set_recipe", true, "completed", nil, {
    unit_number = un,
    recipe = recipe_name
  })
end

function actions.start_research(char, params)
  local tech_name = params.tech_name or params.technology or params.name
  if not tech_name then
    return record_instant_result("start_research", false, "failed", "missing_tech_name", {})
  end
  local force = char.force
  local tech = force.technologies[tech_name]
  if not tech then
    return record_instant_result("start_research", false, "failed", "unknown_technology", {tech_name = tech_name})
  end
  if not tech.enabled or not force.research_enabled then
    return record_instant_result("start_research", false, "failed", "research_disabled", {tech_name = tech_name})
  end
  if tech.researched then
    return record_instant_result("start_research", false, "failed", "already_researched", {tech_name = tech_name})
  end

  local missing_prereqs = {}
  for pname, ptech in pairs(tech.prerequisites) do
    if not ptech.researched then
      missing_prereqs[#missing_prereqs + 1] = pname
    end
  end
  if #missing_prereqs > 0 then
    table.sort(missing_prereqs)
    return record_instant_result("start_research", false, "failed", "missing_prerequisites", {
      tech_name = tech_name,
      missing_prerequisites = missing_prereqs
    })
  end

  if tech.prototype.research_trigger then
    return record_instant_result("start_research", false, "failed", "trigger_research", {})
  end
  for _, queued in pairs(force.research_queue or {}) do
    if queued.name == tech_name then
      return record_instant_result("start_research", false, "failed", "already_queued", {})
    end
  end
  local added = force.add_research(tech_name)
  if not added then
    return record_instant_result("start_research", false, "failed", "add_research_failed", {tech_name = tech_name})
  end

  return record_instant_result("start_research", true, "completed", nil, {
    tech_name = tech_name,
    current_research = force.current_research and force.current_research.name or nil
  })
end

-- === Multi-tick (on_tick state machine) actions ===

function actions.start_walk_to(char, params)
  local x = tonumber(params.x)
  local y = tonumber(params.y)
  if x == nil or y == nil then
    return record_instant_result("walk_to", false, "failed", "missing_coordinates", {})
  end
  local radius = tonumber(params.radius) or 1.5
  local max_ticks = math.floor(tonumber(params.max_ticks) or 1800)

  if dist_xy(char.position, {x = x, y = y}) <= radius then
    return record_instant_result("walk_to", true, "completed", nil, {
      position = {x = obs.round2(char.position.x), y = obs.round2(char.position.y)},
      distance = obs.round2(dist_xy(char.position, {x = x, y = y}))
    })
  end

  return begin_async_action({
    type = "walk_to",
    target_pos = {x = x, y = y},
    radius = radius,
    max_ticks = max_ticks,
    walk_state = {
      last_check_tick = game.tick,
      last_check_pos = {x = char.position.x, y = char.position.y},
      stuck_count = 0,
      avoid_step = 1,
      avoid_until_tick = 0
    }
  })
end

function actions.start_mine_nearest(char, params)
  local rname = params.resource_name or params.name
  local count = math.floor(tonumber(params.count) or 1)
  local default_ticks = math.max(1800, count * 120 + 1200)
  local max_ticks = math.floor(tonumber(params.max_ticks) or default_ticks)
  local search_radius = tonumber(params.search_radius) or 160

  if not rname then
    return record_instant_result("mine_nearest", false, "failed", "missing_resource_name", {})
  end
  if count <= 0 then
    return record_instant_result("mine_nearest", false, "failed", "invalid_count", {count = count})
  end

  if rname ~= "wood" and (not prototypes.entity[rname] or prototypes.entity[rname].type ~= "resource") then
    return record_instant_result("mine_nearest", false, "failed", "unknown_resource", {})
  end
  local target = find_nearest_mineable(char.surface, char.position, rname, search_radius, char, nil)
  if not target then
    return record_instant_result("mine_nearest", false, "failed", "resource_not_found", {
      resource_name = rname,
      search_radius = search_radius
    })
  end

  local prod_name = first_mine_product_name(target)
  if not prod_name then
    return record_instant_result("mine_nearest", false, "failed", "not_hand_minable", {})
  end
  local start_inv_count = char.get_main_inventory().get_item_count(prod_name)

  return begin_async_action({
    type = "mine_nearest",
    resource_name = rname,
    product_name = prod_name,
    count = count,
    start_inv_count = start_inv_count,
    search_radius = search_radius,
    max_ticks = max_ticks,
    target_entity = target,
    obstructed_tiles = {},
    retarget_count = 0,
    walk_state = {
      last_check_tick = game.tick,
      last_check_pos = {x = char.position.x, y = char.position.y},
      stuck_count = 0,
      avoid_step = 1,
      avoid_until_tick = 0
    }
  })
end

function actions.start_mine_entity(char, params)
  local un = tonumber(params.unit_number)
  local count = math.floor(tonumber(params.count) or 1)
  local max_ticks = math.floor(tonumber(params.max_ticks) or 1200)

  local target = find_entity_by_unit_number(char.surface, un)
  if not accessible(char, target) and not (target and target.force == game.forces.neutral
      and (target.type == "resource" or target.type == "tree" or target.type == "simple-entity")) then
    return record_instant_result("mine_entity", false, "failed", "entity_not_found", {unit_number = un})
  end
  if count <= 0 then
    return record_instant_result("mine_entity", false, "failed", "invalid_count", {count = count})
  end

  local prod_name = first_mine_product_name(target)
  if not prod_name then
    return record_instant_result("mine_entity", false, "failed", "not_hand_minable", {})
  end
  local start_inv_count = char.get_main_inventory().get_item_count(prod_name)

  return begin_async_action({
    type = "mine_entity",
    unit_number = un,
    target_entity = target,
    product_name = prod_name,
    count = count,
    start_inv_count = start_inv_count,
    max_ticks = max_ticks,
    walk_state = {
      last_check_tick = game.tick,
      last_check_pos = {x = char.position.x, y = char.position.y},
      stuck_count = 0,
      avoid_step = 1,
      avoid_until_tick = 0
    }
  })
end

function actions.start_craft(char, params)
  local recipe_name = params.recipe or params.name
  local count = math.floor(tonumber(params.count) or 1)
  local max_ticks = math.floor(tonumber(params.max_ticks) or 3600)

  if not recipe_name then
    return record_instant_result("craft", false, "failed", "missing_recipe", {})
  end
  if count <= 0 then
    return record_instant_result("craft", false, "failed", "invalid_count", {count = count})
  end

  local recipe = char.force.recipes[recipe_name]
  if not recipe then
    return record_instant_result("craft", false, "failed", "unknown_recipe", {recipe = recipe_name})
  end
  if not recipe.enabled then
    return record_instant_result("craft", false, "failed", "recipe_not_unlocked", {recipe = recipe_name})
  end

  local craftable = char.get_craftable_count(recipe_name)
  if craftable < count then
    local inv = char.get_main_inventory()
    local missing = {}
    for _, ing in ipairs(recipe.ingredients) do
      if ing.type == "item" then
        local need = ing.amount * count
        local have = inv.get_item_count(ing.name)
        if have < need then
          missing[ing.name] = need - have
        end
      else
        missing[ing.name] = ing.amount * count
      end
    end
    return record_instant_result("craft", false, "failed", "insufficient_ingredients", {
      recipe = recipe_name,
      requested = count,
      craftable = craftable,
      missing_ingredients = missing
    })
  end

  if char.crafting_queue_size ~= 0 then
    return record_instant_result("craft", false, "failed", "crafting_queue_busy", {})
  end
  local started = char.begin_crafting{count = count, recipe = recipe_name}
  if started <= 0 then
    return record_instant_result("craft", false, "failed", "begin_crafting_failed", {
      recipe = recipe_name,
      requested = count
    })
  end

  local queued_crafts = {}
  local cq = char.crafting_queue
  if cq then
    for _, entry in ipairs(cq) do
      if entry and entry.recipe and entry.count and entry.count > 0 then
        queued_crafts[#queued_crafts + 1] = {
          recipe = entry.recipe,
          count = entry.count
        }
      end
    end
  end
  if #queued_crafts == 0 then
    queued_crafts[1] = {recipe = recipe_name, count = started}
  end

  return begin_async_action({
    type = "craft",
    recipe = recipe_name,
    count = count,
    started_count = started,
    queued_crafts = queued_crafts,
    max_ticks = max_ticks
  })
end

-- Restore vanilla Factorio 2.1 LuaPlayer parity for headless NPC hand-crafting:
-- Factorio's C++ engine omits item_production_statistics updates and craft-item
-- research_trigger evaluation for detached character entities (no LuaPlayer).
-- Only called AFTER char.begin_crafting genuinely consumed ingredients and finished.
local function record_completed_hand_crafts(char, queued_crafts)
  if not char or not char.valid or type(queued_crafts) ~= "table" then
    return
  end
  local force = char.force
  local surface = char.surface
  local ok_stats, stats = pcall(function()
    return force.get_item_production_statistics(surface)
  end)
  if not ok_stats or not stats then
    return
  end

  local crafted_totals = {}
  for _, item in ipairs(queued_crafts) do
    local r = force.recipes[item.recipe]
    local rcnt = tonumber(item.count) or 0
    if r and rcnt > 0 then
      for _, prod in ipairs(r.products or {}) do
        if prod.type == "item" and prod.name then
          local per = prod.amount or prod.amount_min or 1
          local qty = math.floor(per * rcnt)
          if qty > 0 then
            pcall(function() stats.on_flow(prod.name, qty) end)
            crafted_totals[prod.name] = (crafted_totals[prod.name] or 0) + qty
          end
        end
      end
      for _, ing in ipairs(r.ingredients or {}) do
        if ing.type == "item" and ing.name and ing.amount and ing.amount > 0 then
          local cqty = math.floor(ing.amount * rcnt)
          if cqty > 0 then
            pcall(function() stats.on_flow(ing.name, -cqty) end)
          end
        end
      end
    end
  end

  -- Evaluate craft-item trigger technologies whose prerequisites are all researched.
  for _pass = 1, 4 do
    local unlocked_any = false
    for _, tech in pairs(force.technologies) do
      if tech and tech.valid and tech.enabled and (not tech.researched) then
        local ok_t, trig = pcall(function() return tech.prototype.research_trigger end)
        if ok_t and trig and trig.type == "craft-item" then
          local t_item = type(trig.item) == "table" and trig.item.name or trig.item
          local t_cnt = tonumber(trig.count) or 1
          if t_item and crafted_totals[t_item] and crafted_totals[t_item] > 0 then
            local prereqs_ok = true
            for _, pre in pairs(tech.prerequisites or {}) do
              if not pre.researched then
                prereqs_ok = false
                break
              end
            end
            if prereqs_ok then
              local prev = 0
              local ok_c, c_val = pcall(function() return stats.get_input_count(t_item) end)
              if ok_c and c_val then prev = c_val end
              if (prev + crafted_totals[t_item]) >= t_cnt then
                tech.researched = true
                unlocked_any = true
              end
            end
          end
        end
      end
    end
    if not unlocked_any then
      break
    end
  end
end

function actions.start_clear_obstacles(char, params)
  local x = tonumber(params.x)
  local y = tonumber(params.y)
  if x == nil or y == nil then
    return record_instant_result("clear_obstacles", false, "failed", "missing_coordinates", {})
  end
  local radius = tonumber(params.radius) or 4.0
  if radius < 0.5 then radius = 0.5 end
  if radius > 12.0 then radius = 12.0 end
  local max_count = math.floor(tonumber(params.max_count or params.count) or 8)
  if max_count < 1 then
    return record_instant_result("clear_obstacles", false, "failed", "invalid_count", {max_count = max_count})
  end
  if max_count > 32 then max_count = 32 end
  local default_ticks = math.max(1800, max_count * 240 + 600)
  local max_ticks = math.floor(tonumber(params.max_ticks) or default_ticks)

  local center = {x = x, y = y}
  local target = find_nearest_obstacle_in_area(char.surface, center, radius, char.position, nil)
  if not target then
    return record_instant_result("clear_obstacles", false, "failed", "no_obstacles_found", {
      position = {x = obs.round2(x), y = obs.round2(y)},
      radius = obs.round2(radius)
    })
  end

  local inv = char.get_main_inventory()
  local start_inv = obs.inventory_to_map(inv)
  return begin_async_action({
    type = "clear_obstacles",
    center = center,
    radius = radius,
    max_count = max_count,
    cleared = 0,
    cleared_names = {},
    start_inv = start_inv,
    target_entity = target,
    target_name = target.name,
    target_pos = {x = target.position.x, y = target.position.y},
    skipped_keys = {},
    max_ticks = max_ticks,
    walk_state = {
      last_check_tick = game.tick,
      last_check_pos = {x = char.position.x, y = char.position.y},
      stuck_count = 0,
      avoid_step = 1,
      avoid_until_tick = 0
    }
  })
end

function actions.start_wait_ticks(params)
  local ticks = math.floor(tonumber(params.ticks) or 60)
  if ticks <= 0 then
    return record_instant_result("wait_ticks", true, "completed", nil, {waited = 0})
  end
  return begin_async_action({
    type = "wait_ticks",
    target_tick = game.tick + ticks - 1,
    ticks = ticks,
    max_ticks = ticks + 60
  })
end

-- === Per-tick driver ===

function actions.on_tick()
  local act = storage.action
  if not act then
    if storage.config.pause_when_idle and #game.connected_players == 0 and not game.tick_paused then
      game.tick_paused = true
    end
    return
  end

  local char = storage.character
  local elapsed = game.tick - act.started_tick + 1

  if act.type == "wait_ticks" then
    if game.tick >= act.target_tick then
      finish_action(true, "completed", nil, {waited = elapsed})
    end
    return
  end

  if not char or not char.valid then
    finish_action(false, "failed", "agent_character_invalid", {})
    return
  end

  if act.type == "place_entity" then
    local surface = char.surface
    local can_now = surface.can_place_entity{
      name = act.entity_name,
      position = act.req_pos,
      direction = act.dir,
      force = char.force,
      build_check_type = defines.build_check_type.manual
    }
    if can_now then
      local ok_p, reason_p, details_p = execute_place_now(
        char,
        act.item_name,
        act.entity_name,
        act.req_pos,
        act.dir,
        {
          stepped_aside = true,
          step_aside_from = {x = obs.round2(act.start_pos.x), y = obs.round2(act.start_pos.y)},
          step_aside_to = {x = obs.round2(char.position.x), y = obs.round2(char.position.y)}
        }
      )
      if ok_p then
        finish_action(true, "completed", nil, details_p)
      else
        finish_action(false, "failed", reason_p, details_p)
      end
      return
    end
    local dist_step = dist_xy(char.position, act.step_pos)
    if dist_step <= 0.3 or elapsed >= act.max_ticks or (act.walk_state.stuck_count or 0) >= 6 then
      local place_proto = prototypes.entity[act.entity_name]
      local blockers, tile_name, obstacles = collect_place_blockers(surface, act.req_pos, place_proto, act.dir)
      local fail_details = {
        entity = act.entity_name,
        position = {x = obs.round2(act.req_pos.x), y = obs.round2(act.req_pos.y)},
        direction = obs.DIR_NAMES[act.dir] or tostring(act.dir),
        blocking_entities = blockers,
        tile = tile_name,
        step_aside_attempted = true
      }
      if #obstacles > 0 then
        fail_details.blocking_obstacles = obstacles
      end
      finish_action(false, "failed", "cannot_place_entity", fail_details)
      return
    end
    step_walk_towards(char, act.step_pos, act.walk_state)
    return
  end

  if act.type == "walk_to" then
    local dist = dist_xy(char.position, act.target_pos)
    if dist <= act.radius then
      finish_action(true, "completed", nil, {
        position = {x = obs.round2(char.position.x), y = obs.round2(char.position.y)},
        distance = obs.round2(dist)
      })
      return
    end
    if elapsed >= act.max_ticks then
      finish_action(false, "timeout", "walk_timeout", {
        position = {x = obs.round2(char.position.x), y = obs.round2(char.position.y)},
        distance = obs.round2(dist)
      })
      return
    end
    if (act.walk_state.stuck_count or 0) >= 12 then
      finish_action(false, "failed", "stuck", {
        position = {x = obs.round2(char.position.x), y = obs.round2(char.position.y)},
        distance = obs.round2(dist)
      })
      return
    end
    step_walk_towards(char, act.target_pos, act.walk_state)
    return
  end

  if act.type == "mine_nearest" or act.type == "mine_entity" then
    local inv = char.get_main_inventory()
    local gained = inv.get_item_count(act.product_name) - act.start_inv_count
    if gained >= act.count then
      finish_action(true, "completed", nil, {
        item = act.product_name,
        gained = gained,
        requested = act.count
      })
      return
    end

    if elapsed >= act.max_ticks then
      finish_action(false, "timeout", "mine_timeout", {
        item = act.product_name,
        gained = gained,
        requested = act.count
      })
      return
    end

    local target = act.target_entity
    if not target or not target.valid then
      if act.type == "mine_entity" then
        -- Non-resource entity mined away or resource tile depleted
        finish_action(false, "failed", "entity_depleted", {
          item = act.product_name,
          gained = gained,
          requested = act.count
        })
        return
      else
        -- Retarget next nearest exposed resource tile
        target = find_nearest_mineable(
          char.surface, char.position, act.resource_name, act.search_radius, char, act.obstructed_tiles
        )
        if not target then
          finish_action(false, "failed", "resource_depleted", {
            resource_name = act.resource_name,
            item = act.product_name,
            gained = gained,
            requested = act.count
          })
          return
        end
        act.target_entity = target
        act.walk_state = {
          last_check_tick = game.tick,
          last_check_pos = {x = char.position.x, y = char.position.y},
          stuck_count = 0,
          avoid_step = 1,
          avoid_until_tick = 0
        }
      end
    end

    if target.surface ~= char.surface or not target.minable_flag then
      finish_action(false, "failed", "mining_target_unavailable", {})
      return
    end
    if char.can_reach_entity(target) then
      char.walking_state = {walking = false}
      char.update_selected_entity(target.position)
      if char.selected ~= target then
        if act.type == "mine_nearest" then
          act.obstructed_tiles = act.obstructed_tiles or {}
          act.obstructed_tiles[tile_pos_key(target.position)] = true
          act.retarget_count = (act.retarget_count or 0) + 1
          if act.retarget_count <= 12 then
            local alt = find_nearest_mineable(
              char.surface, char.position, act.resource_name, act.search_radius, char, act.obstructed_tiles
            )
            if alt then
              act.target_entity = alt
              act.walk_state = {
                last_check_tick = game.tick,
                last_check_pos = {x = char.position.x, y = char.position.y},
                stuck_count = 0,
                avoid_step = 1,
                avoid_until_tick = 0
              }
              return
            end
          end
        end
        finish_action(false, "failed", "mining_target_obstructed", {})
        return
      end
      char.mining_state = {mining = true, position = target.position}
    else
      char.mining_state = {mining = false}
      if (act.walk_state.stuck_count or 0) >= 12 then
        finish_action(false, "failed", "stuck_walking_to_mine", {
          item = act.product_name,
          gained = gained,
          position = {x = obs.round2(char.position.x), y = obs.round2(char.position.y)}
        })
        return
      end
      step_walk_towards(char, target.position, act.walk_state)
    end
    return
  end

  if act.type == "clear_obstacles" then
    local function compute_gained()
      local cur_inv = obs.inventory_to_map(char.get_main_inventory())
      local gained = {}
      for name, cnt in pairs(cur_inv) do
        local prev = (act.start_inv and act.start_inv[name]) or 0
        if cnt > prev then
          gained[name] = cnt - prev
        end
      end
      return gained
    end

    local function count_remaining()
      local found = char.surface.find_entities_filtered{
        position = act.center,
        radius = act.radius,
        type = {"tree", "simple-entity"}
      }
      local rem = 0
      for _, e in ipairs(found) do
        if is_natural_minable_obstacle(e) then
          rem = rem + 1
        end
      end
      return rem
    end

    local target = act.target_entity
    if not target or not target.valid then
      -- Current obstacle was genuinely mined away via normal mining_state ticks
      act.cleared = (act.cleared or 0) + 1
      if act.target_name then
        act.cleared_names[act.target_name] = (act.cleared_names[act.target_name] or 0) + 1
      end
      if act.cleared >= act.max_count then
        finish_action(true, "completed", nil, {
          position = {x = obs.round2(act.center.x), y = obs.round2(act.center.y)},
          radius = obs.round2(act.radius),
          cleared = act.cleared,
          cleared_names = act.cleared_names,
          gained = compute_gained(),
          remaining = count_remaining()
        })
        return
      end
      local next_target = find_nearest_obstacle_in_area(
        char.surface, act.center, act.radius, char.position, act.skipped_keys
      )
      if not next_target then
        finish_action(true, "completed", nil, {
          position = {x = obs.round2(act.center.x), y = obs.round2(act.center.y)},
          radius = obs.round2(act.radius),
          cleared = act.cleared,
          cleared_names = act.cleared_names,
          gained = compute_gained(),
          remaining = count_remaining()
        })
        return
      end
      act.target_entity = next_target
      act.target_name = next_target.name
      act.target_pos = {x = next_target.position.x, y = next_target.position.y}
      act.walk_state = {
        last_check_tick = game.tick,
        last_check_pos = {x = char.position.x, y = char.position.y},
        stuck_count = 0,
        avoid_step = 1,
        avoid_until_tick = 0
      }
      target = next_target
    end

    if elapsed >= act.max_ticks then
      local gained = compute_gained()
      local rem = count_remaining()
      if (act.cleared or 0) > 0 then
        finish_action(true, "completed", nil, {
          position = {x = obs.round2(act.center.x), y = obs.round2(act.center.y)},
          radius = obs.round2(act.radius),
          cleared = act.cleared,
          cleared_names = act.cleared_names,
          gained = gained,
          remaining = rem,
          partial = true
        })
      else
        finish_action(false, "timeout", "clear_timeout", {
          position = {x = obs.round2(act.center.x), y = obs.round2(act.center.y)},
          radius = obs.round2(act.radius),
          cleared = 0,
          gained = gained,
          remaining = rem
        })
      end
      return
    end

    if target.surface ~= char.surface or not is_natural_minable_obstacle(target) then
      act.skipped_keys[tile_pos_key(target.position)] = true
      local alt = find_nearest_obstacle_in_area(
        char.surface, act.center, act.radius, char.position, act.skipped_keys
      )
      if alt then
        act.target_entity = alt
        act.target_name = alt.name
        act.target_pos = {x = alt.position.x, y = alt.position.y}
        return
      end
      local ok_any = (act.cleared or 0) > 0
      finish_action(ok_any, ok_any and "completed" or "failed", ok_any and nil or "obstacle_unavailable", {
        position = {x = obs.round2(act.center.x), y = obs.round2(act.center.y)},
        radius = obs.round2(act.radius),
        cleared = act.cleared or 0,
        cleared_names = act.cleared_names,
        gained = compute_gained(),
        remaining = count_remaining()
      })
      return
    end

    if char.can_reach_entity(target) then
      char.walking_state = {walking = false}
      char.update_selected_entity(target.position)
      if char.selected ~= target then
        act.skipped_keys[tile_pos_key(target.position)] = true
        local alt = find_nearest_obstacle_in_area(
          char.surface, act.center, act.radius, char.position, act.skipped_keys
        )
        if alt then
          act.target_entity = alt
          act.target_name = alt.name
          act.target_pos = {x = alt.position.x, y = alt.position.y}
          act.walk_state = {
            last_check_tick = game.tick,
            last_check_pos = {x = char.position.x, y = char.position.y},
            stuck_count = 0,
            avoid_step = 1,
            avoid_until_tick = 0
          }
          return
        end
        local ok_any = (act.cleared or 0) > 0
        finish_action(ok_any, ok_any and "completed" or "failed", ok_any and nil or "mining_target_obstructed", {
          position = {x = obs.round2(act.center.x), y = obs.round2(act.center.y)},
          radius = obs.round2(act.radius),
          cleared = act.cleared or 0,
          cleared_names = act.cleared_names,
          gained = compute_gained(),
          remaining = count_remaining()
        })
        return
      end
      char.mining_state = {mining = true, position = target.position}
    else
      char.mining_state = {mining = false}
      if (act.walk_state.stuck_count or 0) >= 12 then
        act.skipped_keys[tile_pos_key(target.position)] = true
        local alt = find_nearest_obstacle_in_area(
          char.surface, act.center, act.radius, char.position, act.skipped_keys
        )
        if alt then
          act.target_entity = alt
          act.target_name = alt.name
          act.target_pos = {x = alt.position.x, y = alt.position.y}
          act.walk_state = {
            last_check_tick = game.tick,
            last_check_pos = {x = char.position.x, y = char.position.y},
            stuck_count = 0,
            avoid_step = 1,
            avoid_until_tick = 0
          }
          return
        end
        local ok_any = (act.cleared or 0) > 0
        finish_action(ok_any, ok_any and "completed" or "failed", ok_any and nil or "stuck_walking_to_obstacle", {
          position = {x = obs.round2(act.center.x), y = obs.round2(act.center.y)},
          radius = obs.round2(act.radius),
          cleared = act.cleared or 0,
          cleared_names = act.cleared_names,
          gained = compute_gained(),
          remaining = count_remaining()
        })
        return
      end
      step_walk_towards(char, target.position, act.walk_state)
    end
    return
  end

  if act.type == "craft" then
    if char.crafting_queue_size == 0 then
      record_completed_hand_crafts(char, act.queued_crafts)
      finish_action(true, "completed", nil, {
        recipe = act.recipe,
        crafted = act.started_count
      })
      return
    end
    if elapsed >= act.max_ticks then
      finish_action(false, "timeout", "craft_timeout", {
        recipe = act.recipe,
        remaining_queue_size = char.crafting_queue_size
      })
      return
    end
    return
  end
  actions.fail_current("unknown_action_state")
end

return actions
