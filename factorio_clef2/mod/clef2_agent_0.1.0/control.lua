-- Clef-2 Factorio 2.1.25 Dedicated Agent Mod
-- Provides structured single-line JSON RCON command `/clef2 <json>` without /c achievement warnings.

local obs = require("obs")
local actions = require("actions")

local pause_at_start = require("bootstrap")
local MOD_VERSION = "0.1.0"

local function ensure_storage()
  storage.config = storage.config or {
    pause_when_idle = false,
    default_resource_radius = 96,
    default_entity_radius = 64
  }
  if storage.config.pause_when_idle == nil then
    storage.config.pause_when_idle = false
  end
  if storage.config.default_resource_radius == nil then
    storage.config.default_resource_radius = 96
  end
  if storage.config.default_entity_radius == nil then
    storage.config.default_entity_radius = 64
  end
end

local function grant_scenario_starting_items(char)
  local inv = char.get_main_inventory()
  if not inv or not inv.valid then return end
  local lvl = script.level
  local level_name = lvl and lvl.level_name or ""

  if level_name == "supply" then
    inv.insert{name = "iron-plate", count = 8}
  elseif level_name == "freeplay" then
    if remote.interfaces["freeplay"] and remote.interfaces["freeplay"]["get_created_items"] then
      local ok, items = pcall(function() return remote.call("freeplay", "get_created_items") end)
      if ok and type(items) == "table" then
        for name, cnt in pairs(items) do
          if prototypes.item[name] and cnt > 0 then
            inv.insert{name = name, count = cnt}
          end
        end
        return
      end
    end
    inv.insert{name = "iron-plate", count = 8}
    inv.insert{name = "wood", count = 1}
    inv.insert{name = "burner-mining-drill", count = 1}
    inv.insert{name = "stone-furnace", count = 1}
  end
end

local function init_agent(params)
  ensure_storage()
  params = params or {}

  if params.pause_when_idle ~= nil then
    storage.config.pause_when_idle = (params.pause_when_idle == true)
  end
  if params.game_speed ~= nil then
    local spd = tonumber(params.game_speed)
    if spd and spd > 0 and spd <= 100 then
      game.speed = spd
    end
  end

  local surface = game.surfaces[1]
  if script.level.level_name == "wave-defense" and remote.interfaces.clef2_scenario then
    local scenario = remote.call("clef2_scenario", "read")
    if scenario.battle_surface and scenario.phase == "in_round" then
      surface = game.surfaces[scenario.battle_surface]
    end
  end
  local force = game.forces.player

  -- Ensure starting area is generated and charted
  local spawn = force.get_spawn_position(surface)
  local chart_r = tonumber(params.chart_radius) or 128
  force.chart(surface, {
    {spawn.x - chart_r, spawn.y - chart_r},
    {spawn.x + chart_r, spawn.y + chart_r}
  })

  local char = storage.character
  local freshly_spawned = false
  if not char or not char.valid then
    local req_pos = spawn
    local safe_pos = req_pos
    if not surface.can_place_entity{name = "character", position = safe_pos, force = force} then
      local alt = surface.find_non_colliding_position("character", req_pos, 32, 0.5)
      if not alt then
        return {ok = false, error = "no_safe_spawn", tick = game.tick}
      end
      safe_pos = alt
    end
    char = surface.create_entity{
      name = "character",
      position = safe_pos,
      force = force
    }
    if not char or not char.valid then
      return {
        ok = false,
        error = "failed_to_spawn_character",
        tick = game.tick
      }
    end
    storage.character = char
    freshly_spawned = true

    if not storage.has_spawned and params.starting_items == "scenario" then
      grant_scenario_starting_items(char)
    end
    storage.has_spawned = true
  end

  if storage.config.pause_when_idle and not storage.action and #game.connected_players == 0 then
    game.tick_paused = true
  elseif not storage.config.pause_when_idle and game.tick_paused then
    game.tick_paused = false
  end

  return {
    ok = true,
    tick = game.tick,
    freshly_spawned = freshly_spawned,
    unit_number = char.unit_number,
    surface = char.surface.name,
    position = {x = obs.round2(char.position.x), y = obs.round2(char.position.y)},
    inventory = obs.inventory_to_map(char.get_main_inventory()),
    pause_when_idle = storage.config.pause_when_idle,
    tick_paused = game.tick_paused
  }
end

-- Validate before passing JSON values into unsigned or fixed-point engine APIs.
local bounds = {
  x = {-1000000, 1000000}, y = {-1000000, 1000000},
  radius = {0, 512}, search_radius = {0.01, 512}, chart_radius = {1, 512},
  resource_radius = {0, 512}, entity_radius = {0, 512}, water_radius = {0, 512},
  default_resource_radius = {0, 512}, default_entity_radius = {0, 512},
  game_speed = {0.01, 100}, max_entities = {0, 10000, true},
  unit_number = {1, 4294967295, true}, count = {1, 1000000, true},
  max_count = {1, 64, true},
  max_ticks = {1, 2147483647, true}, ticks = {0, 2147483647, true}
}
local function validate(req)
  for key, range in pairs(bounds) do
    local n = req[key]
    if n ~= nil and (type(n) ~= "number" or n ~= n or n < range[1] or n > range[2]
        or (range[3] and n ~= math.floor(n))) then
      return "invalid_" .. key
    end
  end
  for _, key in ipairs({"item", "name", "recipe", "resource_name", "tech_name",
                         "technology", "inventory_type", "filter", "starting_items"}) do
    if req[key] ~= nil and type(req[key]) ~= "string" then return "invalid_" .. key end
  end
  for _, key in ipairs({"pause_when_idle", "find_non_colliding", "auto_init", "avoid_self_collision"}) do
    if req[key] ~= nil and type(req[key]) ~= "boolean" then return "invalid_" .. key end
  end
end

local function dispatch_command(req)
  ensure_storage()
  if type(req) ~= "table" then
    return {ok = false, error = "invalid_request_json", tick = game.tick}
  end

  local cmd = req.cmd or req.action
  if type(cmd) ~= "string" or cmd == "" then
    return {ok = false, error = "missing_cmd", tick = game.tick}
  end

  local invalid = validate(req)
  if invalid then
    return {ok = false, accepted = false, error = invalid, reason = invalid, tick = game.tick}
  end

  -- Non-mutating / management commands (allowed even when busy)
  if cmd == "ping" then
    return {
      ok = true,
      tick = game.tick,
      mod_version = MOD_VERSION,
      busy = (storage.action ~= nil),
      action_id = storage.action and storage.action.id,
      bootstrapping = storage.bootstrapping,
      tick_paused = game.tick_paused,
      active_mods = script.active_mods
    }
  elseif cmd == "init_agent" then
    if storage.action then return {ok = false, error = "agent_busy", busy = true, tick = game.tick} end
    if req.x or req.y then return {ok = false, error = "custom_spawn_not_allowed", tick = game.tick} end
    return init_agent(req)
  elseif cmd == "get_state" then
    if req.auto_init and not storage.has_spawned and not storage.action then
      local init = init_agent(req)
      if not init.ok then return init end
    end
    return obs.build_state(req)
  elseif cmd == "get_recipes" then
    local force = game.forces.player
    local char = storage.character
    local detailed = req.detailed
    if detailed == nil then detailed = true end
    return {
      ok = true,
      tick = game.tick,
      recipes = obs.collect_available_recipes(
        force,
        (char and char.valid) and char or nil,
        detailed,
        req.filter,
        req.craftable_only == true
      )
    }
  elseif cmd == "set_config" then
    if req.pause_when_idle ~= nil then
      storage.config.pause_when_idle = (req.pause_when_idle == true)
      if storage.config.pause_when_idle and not storage.action and #game.connected_players == 0 then
        game.tick_paused = true
      elseif not storage.config.pause_when_idle then
        game.tick_paused = false
      end
    end
    if req.default_resource_radius ~= nil then
      storage.config.default_resource_radius = tonumber(req.default_resource_radius) or 96
    end
    if req.default_entity_radius ~= nil then
      storage.config.default_entity_radius = tonumber(req.default_entity_radius) or 64
    end
    if req.game_speed ~= nil then
      local spd = tonumber(req.game_speed)
      if spd and spd > 0 and spd <= 100 then
        game.speed = spd
      end
    end
    return {
      ok = true,
      tick = game.tick,
      config = storage.config,
      game_speed = game.speed,
      tick_paused = game.tick_paused
    }
  elseif cmd == "stop_action" then
    return actions.stop_action(req.action_id)
  end

  -- Action commands: require agent idle (unless caller stops first)
  if storage.action ~= nil then
    return {
      ok = false,
      accepted = false,
      busy = true,
      error = "agent_busy",
      current_action = storage.action.type,
      tick = game.tick
    }
  end

  if cmd == "wait_ticks" then
    return actions.start_wait_ticks(req)
  end

  local char = storage.character
  if not char or not char.valid then
    return {ok = false, error = "agent_character_unavailable", tick = game.tick}
  end

  if cmd == "walk_to" then
    return actions.start_walk_to(char, req)
  elseif cmd == "mine_nearest" then
    return actions.start_mine_nearest(char, req)
  elseif cmd == "mine_entity" then
    return actions.start_mine_entity(char, req)
  elseif cmd == "clear_obstacles" then
    return actions.start_clear_obstacles(char, req)
  elseif cmd == "craft" then
    return actions.start_craft(char, req)
  elseif cmd == "place_entity" then
    return actions.place_entity(char, req)
  elseif cmd == "insert_item" then
    return actions.insert_item(char, req)
  elseif cmd == "take_item" then
    return actions.take_item(char, req)
  elseif cmd == "set_recipe" then
    return actions.set_recipe(char, req)
  elseif cmd == "start_research" then
    return actions.start_research(char, req)
  else
    return {ok = false, error = "unknown_cmd", cmd = cmd, tick = game.tick}
  end
end

local function emit_json(tbl)
  local encoded = helpers.table_to_json(tbl)
  encoded = string.gsub(encoded, "[\r\n]+", " ")
  if rcon then
    rcon.print(encoded)
  else
    game.print(encoded)
  end
end

local function handle_clef2_command(command)
  if command.player_index then return end  -- RCON only
  local ok, result = pcall(function()
    local raw = command.parameter or ""
    raw = string.match(raw, "^%s*(.-)%s*$")
    if raw == "" then
      return {ok = true, tick = game.tick, mod_version = MOD_VERSION, hint = "Pass JSON payload e.g. /clef2 {\"cmd\":\"get_state\"}"}
    end
    local req = helpers.json_to_table(raw)
    if req == nil then
      return {ok = false, error = "json_parse_error", raw = raw, tick = game.tick}
    end
    return dispatch_command(req)
  end)

  if ok then ok, result = pcall(emit_json, result) end
  if not ok then
    emit_json({
      ok = false,
      error = "internal_lua_error",
      message = tostring(result),
      tick = game.tick
    })
  end
end

commands.add_command("clef2", "Clef-2 structured JSON RCON interface", handle_clef2_command)

script.on_init(function()
  ensure_storage()
  storage.bootstrapping = pause_at_start
end)

script.on_configuration_changed(function()
  ensure_storage()
end)

script.on_event(defines.events.on_tick, function()
  ensure_storage()
  if storage.bootstrapping then
    -- Let the base scenario initialize its first objective before pausing.
    if game.tick < 3 then return end
    storage.bootstrapping = false
    storage.config.pause_when_idle = true
  end
  local ok, err = pcall(actions.on_tick)
  if not ok then
    log("clef2_agent on_tick: " .. tostring(err))
    actions.fail_current("tick_error")
  end
end)
