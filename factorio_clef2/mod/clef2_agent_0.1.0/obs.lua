-- Clef-2 Factorio 2.1.25 Agent Mod: Structured Observation Module
local obs = {}

local DIR_NAMES = {}
for name, val in pairs(defines.direction) do
  DIR_NAMES[val] = name
end

local STATUS_NAMES = {}
for name, val in pairs(defines.entity_status) do
  STATUS_NAMES[val] = name
end

local TRACKED_STATS_ITEMS = {
  "iron-ore",
  "copper-ore",
  "coal",
  "stone",
  "wood",
  "iron-plate",
  "copper-plate",
  "steel-plate",
  "stone-brick",
  "iron-gear-wheel",
  "copper-cable",
  "electronic-circuit",
  "stone-furnace",
  "burner-mining-drill",
  "electric-mining-drill",
  "transport-belt",
  "inserter",
  "assembling-machine-1",
  "pipe",
  "offshore-pump",
  "boiler",
  "steam-engine",
  "small-electric-pole",
  "lab",
  "automation-science-pack",
  "logistic-science-pack"
}

local CORE_EARLY_TECHS = {
  "steam-power",
  "electronics",
  "automation-science-pack",
  "automation",
  "logistic-science-pack",
  "logistics",
  "electric-mining-drill",
  "steel-processing",
  "landfill",
  "circuit-network",
  "toolbelt",
  "automation-2",
  "fast-inserter",
  "radar",
  "lamp",
  "gun-turret"
}

local WATER_TILE_NAMES = {
  "water",
  "deepwater",
  "water-shallow",
  "water-mud",
  "water-green",
  "deepwater-green"
}

local CARDINAL_DIRS = {
  defines.direction.north,
  defines.direction.east,
  defines.direction.south,
  defines.direction.west
}

local function round2(v)
  return math.floor(v * 100 + 0.5) / 100
end

obs.round2 = round2
obs.DIR_NAMES = DIR_NAMES
obs.STATUS_NAMES = STATUS_NAMES

function obs.inventory_to_map(inv)
  local out = {}
  if not inv or not inv.valid then
    return out
  end
  local contents = inv.get_contents()
  for _, stack in ipairs(contents) do
    local name = stack.name
    local count = stack.count or 0
    if name and count > 0 then
      out[name] = (out[name] or 0) + count
    end
  end
  return out
end

local function is_nonempty_map(tbl)
  return next(tbl) ~= nil
end

function obs.cluster_resources(surface, origin, radius)
  local resources = surface.find_entities_filtered{
    position = origin,
    radius = radius,
    type = "resource"
  }

  -- Bucket tiles into 8x8 cells per resource name, then BFS merge 8-neighbors.
  local cell_size = 8
  local by_name = {}
  for _, e in ipairs(resources) do
    if e.valid and e.amount and e.amount > 0 then
      local rname = e.name
      local bucket = by_name[rname]
      if not bucket then
        bucket = {}
        by_name[rname] = bucket
      end
      local p = e.position
      local cx = math.floor(p.x / cell_size)
      local cy = math.floor(p.y / cell_size)
      local key = cx .. ":" .. cy
      local cell = bucket[key]
      if not cell then
        cell = {
          cx = cx,
          cy = cy,
          sum_x = 0,
          sum_y = 0,
          tile_count = 0,
          total_amount = 0,
          best_d2 = math.huge,
          best_x = p.x,
          best_y = p.y
        }
        bucket[key] = cell
      end
      cell.sum_x = cell.sum_x + p.x
      cell.sum_y = cell.sum_y + p.y
      cell.tile_count = cell.tile_count + 1
      cell.total_amount = cell.total_amount + e.amount
      local dx = p.x - origin.x
      local dy = p.y - origin.y
      local d2 = dx * dx + dy * dy
      if d2 < cell.best_d2 then
        cell.best_d2 = d2
        cell.best_x = p.x
        cell.best_y = p.y
      end
    end
  end

  local clusters = {}
  for rname, cells in pairs(by_name) do
    local visited = {}
    for key, start_cell in pairs(cells) do
      if not visited[key] then
        local queue = {start_cell}
        local qhead = 1
        visited[key] = true

        local sum_x = 0
        local sum_y = 0
        local tile_count = 0
        local total_amount = 0
        local best_d2 = math.huge
        local best_x = start_cell.best_x
        local best_y = start_cell.best_y

        while qhead <= #queue do
          local cur = queue[qhead]
          qhead = qhead + 1
          sum_x = sum_x + cur.sum_x
          sum_y = sum_y + cur.sum_y
          tile_count = tile_count + cur.tile_count
          total_amount = total_amount + cur.total_amount
          if cur.best_d2 < best_d2 then
            best_d2 = cur.best_d2
            best_x = cur.best_x
            best_y = cur.best_y
          end

          for ox = -1, 1 do
            for oy = -1, 1 do
              if not (ox == 0 and oy == 0) then
                local nkey = (cur.cx + ox) .. ":" .. (cur.cy + oy)
                local ncell = cells[nkey]
                if ncell and not visited[nkey] then
                  visited[nkey] = true
                  queue[#queue + 1] = ncell
                end
              end
            end
          end
        end

        clusters[#clusters + 1] = {
          name = rname,
          center = {x = round2(sum_x / tile_count), y = round2(sum_y / tile_count)},
          nearest = {x = round2(best_x), y = round2(best_y)},
          distance = round2(math.sqrt(best_d2)),
          total_amount = total_amount,
          tile_count = tile_count
        }
      end
    end
  end

  table.sort(clusters, function(a, b)
    if a.distance ~= b.distance then return a.distance < b.distance end
    if a.name ~= b.name then return a.name < b.name end
    if a.center.x ~= b.center.x then return a.center.x < b.center.x end
    return a.center.y < b.center.y
  end)

  return clusters
end

local INV_CRAFTER_INPUT = defines.inventory.crafter_input
  or defines.inventory.furnace_source
  or defines.inventory.assembling_machine_input
local INV_CRAFTER_OUTPUT = defines.inventory.crafter_output
  or defines.inventory.furnace_result
  or defines.inventory.assembling_machine_output

local function safe_get_inv(e, inv_id)
  if not inv_id then return nil end
  return e.get_inventory(inv_id)
end

local function summarize_entity_inventories(e)
  local invs = {}

  local fuel_inv = e.get_fuel_inventory()
  if fuel_inv then
    local m = obs.inventory_to_map(fuel_inv)
    if is_nonempty_map(m) then invs.fuel = m end
  end

  local etype = e.type
  if etype == "furnace" or etype == "assembling-machine" then
    local src = obs.inventory_to_map(safe_get_inv(e, INV_CRAFTER_INPUT))
    local res = obs.inventory_to_map(safe_get_inv(e, INV_CRAFTER_OUTPUT))
    if is_nonempty_map(src) then invs.input = src end
    if is_nonempty_map(res) then invs.output = res end
  elseif etype == "container" or etype == "logistic-container" then
    local c = obs.inventory_to_map(safe_get_inv(e, defines.inventory.chest))
    if is_nonempty_map(c) then invs.chest = c end
  elseif etype == "lab" then
    local c = obs.inventory_to_map(safe_get_inv(e, defines.inventory.lab_input))
    if is_nonempty_map(c) then invs.input = c end
  end

  if is_nonempty_map(invs) then
    return invs
  end
  return nil
end

local FLUID_DIAG_TYPES = {
  ["offshore-pump"] = true,
  ["boiler"] = true,
  ["generator"] = true,
  ["pipe"] = true,
  ["pipe-to-ground"] = true,
  ["storage-tank"] = true
}

local function summarize_entity_fluids(e)
  local ok_fc, fc = pcall(function() return e.fluids_count end)
  if not ok_fc or not fc or fc <= 0 then
    return nil
  end
  local fluids = {}
  for i = 1, fc do
    local ok_f, fl = pcall(function() return e.get_fluid(i) end)
    if ok_f and fl and fl.name and (fl.amount or 0) > 0 then
      local amt = round2(fl.amount)
      local temp = fl.temperature ~= nil and round2(fl.temperature) or nil
      local cur = fluids[fl.name]
      if cur then
        cur.amount = round2(cur.amount + amt)
        if temp ~= nil then cur.temperature = temp end
      else
        fluids[fl.name] = {amount = amt, temperature = temp}
      end
    end
  end
  return fluids
end

local function get_entity_recipe_name(e)
  if e.type == "assembling-machine" or e.type == "furnace" then
    local ok, recipe = pcall(function() return e.get_recipe() end)
    if ok and recipe then
      return recipe.name
    end
  end
  return nil
end

function obs.collect_nearby_entities(surface, force, origin, radius, agent_unit_number, max_entities)
  local found = surface.find_entities_filtered{
    position = origin,
    radius = radius,
    force = force
  }

  local seen = {}
  local items = {}

  local function push_entity(e)
    if not e or not e.valid then return end
    local un = e.unit_number
    if not un or un == agent_unit_number or seen[un] then return end
    if e.type == "resource" or e.type == "tree" or e.type == "simple-entity" then return end
    seen[un] = true
    local p = e.position
    local dx = p.x - origin.x
    local dy = p.y - origin.y
    local dist = math.sqrt(dx * dx + dy * dy)

    local entry = {
      unit_number = un,
      name = e.name,
      type = e.type,
      position = {x = round2(p.x), y = round2(p.y)},
      distance = round2(dist),
      direction = DIR_NAMES[e.direction] or tostring(e.direction),
      direction_id = e.direction
    }
    if e.status ~= nil then
      entry.status = STATUS_NAMES[e.status] or tostring(e.status)
    end
    local rname = get_entity_recipe_name(e)
    if rname then
      entry.recipe = rname
    end
    local invs = summarize_entity_inventories(e)
    if invs then
      entry.inventories = invs
      if invs.fuel then
        local fc = 0
        for _, cnt in pairs(invs.fuel) do
          fc = fc + (cnt or 0)
        end
        entry.fuel_count = fc
      end
    end
    local ok_burner, b_rem = pcall(function()
      return e.burner and e.burner.remaining_burning_fuel or 0
    end)
    if ok_burner and b_rem and b_rem > 0 then
      entry.burner_fuel_j = round2(b_rem)
    end
    if e.type == "mining-drill" or e.type == "inserter" then
      local ok_dp, dp = pcall(function() return e.drop_position end)
      if ok_dp and dp and dp.x ~= nil and dp.y ~= nil then
        entry.drop_position = {x = round2(dp.x), y = round2(dp.y)}
      end
      local ok_dt, dt = pcall(function() return e.drop_target end)
      if ok_dt and dt and dt.valid and dt.unit_number then
        entry.drop_target_unit_number = dt.unit_number
      end
    end
    if e.type == "inserter" then
      local ok_pp, pp = pcall(function() return e.pickup_position end)
      if ok_pp and pp and pp.x ~= nil and pp.y ~= nil then
        entry.pickup_position = {x = round2(pp.x), y = round2(pp.y)}
      end
      local ok_pt, pt = pcall(function() return e.pickup_target end)
      if ok_pt and pt and pt.valid and pt.unit_number then
        entry.pickup_target_unit_number = pt.unit_number
      end
    end
    if e.type == "mining-drill" then
      local ok_mt, mt = pcall(function() return e.mining_target end)
      if ok_mt and mt and mt.valid and mt.name then
        entry.mining_target = mt.name
      end
    end
    if FLUID_DIAG_TYPES[e.type] then
      local fluids = summarize_entity_fluids(e)
      if fluids ~= nil then
        entry.fluids = fluids
      end
    end
    if e.type == "generator" or e.type == "lab" or e.type == "electric-pole"
      or e.type == "assembling-machine" or e.type == "inserter" or e.type == "mining-drill"
    then
      local ok_net, net_id = pcall(function() return e.electric_network_id end)
      local has_net = (ok_net and net_id ~= nil)
      if has_net then
        entry.electric_network_id = net_id
      end
      if e.type == "generator" then
        entry.electric_connected = has_net
        local ok_eg, eg = pcall(function() return e.energy_generated_last_tick end)
        if ok_eg and eg ~= nil then
          entry.power_output_kw = round2((eg or 0) * 60.0 / 1000.0)
        end
        local ok_mp, mp = pcall(function() return e.prototype.get_max_power_output() end)
        if ok_mp and mp and mp > 0 then
          entry.max_power_output_kw = round2(mp * 60.0 / 1000.0)
        end
      elseif e.type == "electric-pole" then
        entry.electric_connected = has_net
      else
        local ok_es, is_elec = pcall(function()
          return e.prototype.electric_energy_source_prototype ~= nil
        end)
        if ok_es and is_elec then
          entry.electric_connected = has_net
        end
      end
    end
    items[#items + 1] = entry
  end

  for _, e in ipairs(found) do
    push_entity(e)
  end

  -- Also include scenario delivery chests (e.g. red-chest in base/supply) regardless of force.
  local red_chests = surface.find_entities_filtered{
    position = origin,
    radius = radius,
    name = "red-chest"
  }
  for _, e in ipairs(red_chests) do
    push_entity(e)
  end

  table.sort(items, function(a, b)
    if a.distance ~= b.distance then return a.distance < b.distance end
    return a.unit_number < b.unit_number
  end)

  local limit = max_entities or 100
  if #items > limit then
    local trimmed = {}
    for i = 1, limit do
      trimmed[i] = items[i]
    end
    return trimmed, #items
  end
  return items, #items
end

function obs.collect_production_stats(force, surface)
  local produced = {}
  local consumed = {}

  local ok, stats = pcall(function()
    return force.get_item_production_statistics(surface)
  end)
  if not ok or not stats then
    return {produced = produced, consumed = consumed}
  end

  local ok_in, input_counts = pcall(function() return stats.input_counts end)
  local ok_out, output_counts = pcall(function() return stats.output_counts end)

  if ok_in and type(input_counts) == "table" then
    for name, cnt in pairs(input_counts) do
      if cnt and cnt > 0 then
        produced[name] = cnt
      end
    end
  end
  if ok_out and type(output_counts) == "table" then
    for name, cnt in pairs(output_counts) do
      if cnt and cnt > 0 then
        consumed[name] = cnt
      end
    end
  end

  -- Ensure tracked keys are populated if get_input_count works even when input_counts is empty.
  if not next(produced) then
    for _, name in ipairs(TRACKED_STATS_ITEMS) do
      local ok1, c1 = pcall(function() return stats.get_input_count(name) end)
      if ok1 and c1 and c1 > 0 then
        produced[name] = c1
      end
      local ok2, c2 = pcall(function() return stats.get_output_count(name) end)
      if ok2 and c2 and c2 > 0 then
        consumed[name] = c2
      end
    end
  end

  return {
    produced = produced,
    consumed = consumed
  }
end

function obs.collect_scenario_info(surface)
  local lvl = script.level
  local info = {
    level_name = lvl and lvl.level_name or nil,
    mod_name = lvl and lvl.mod_name or nil,
    campaign_name = lvl and lvl.campaign_name or nil,
    game_finished = game.finished,
    active_mods = script.active_mods
  }

  if remote.interfaces.clef2_scenario then
    for key, value in pairs(remote.call("clef2_scenario", "read")) do
      info[key] = value
    end
  end
  if info.level_name ~= "supply" then return info end
  -- Only supply treats red chests as delivery targets.
  local red_chests = surface.find_entities_filtered{name = "red-chest"}
  if #red_chests > 0 then
    local chest_list = {}
    for _, ch in ipairs(red_chests) do
      if ch.valid then
        local inv = ch.get_inventory(defines.inventory.chest)
        chest_list[#chest_list + 1] = {
          unit_number = ch.unit_number,
          position = {x = round2(ch.position.x), y = round2(ch.position.y)},
          contents = obs.inventory_to_map(inv)
        }
      end
    end
    table.sort(chest_list, function(a, b) return a.unit_number < b.unit_number end)
    info.delivery_chests = chest_list
  end

  return info
end

function obs.collect_available_recipes(force, character, detailed, filter_substr, craftable_only)
  local list = {}
  for name, recipe in pairs(force.recipes) do
    if recipe.enabled then
      local match = true
      if filter_substr and filter_substr ~= "" then
        if not string.find(name, filter_substr, 1, true) then
          match = false
        end
      end
      local craftable = 0
      if character and character.valid then
        local ok, c = pcall(function() return character.get_craftable_count(name) end)
        if ok and c then craftable = c end
      end
      if match and (not craftable_only or craftable > 0) then
        if detailed then
          local ingredients = {}
          for _, ing in ipairs(recipe.ingredients) do
            ingredients[#ingredients + 1] = {
              name = ing.name,
              type = ing.type,
              amount = ing.amount
            }
          end
          local products = {}
          for _, prod in ipairs(recipe.products) do
            products[#products + 1] = {
              name = prod.name,
              type = prod.type,
              amount = prod.amount or prod.amount_min or 1
            }
          end
          local cats = {}
          local ok_cats, raw_cats = pcall(function() return recipe.categories end)
          if ok_cats and type(raw_cats) == "table" then
            for k, v in pairs(raw_cats) do
              if type(k) == "string" and v then
                cats[#cats + 1] = k
              elseif type(v) == "string" then
                cats[#cats + 1] = v
              end
            end
            table.sort(cats)
          end
          list[#list + 1] = {
            name = name,
            categories = cats,
            category = cats[1] or "crafting",
            energy = recipe.energy,
            craftable_count = craftable,
            ingredients = ingredients,
            products = products
          }
        else
          list[#list + 1] = name
        end
      end
    end
  end

  if detailed then
    table.sort(list, function(a, b) return a.name < b.name end)
  else
    table.sort(list)
  end
  return list
end

function obs.collect_force_entity_summary(surface, force, agent_unit_number)
  local summary = {}
  local found = surface.find_entities_filtered{force = force}
  for _, e in ipairs(found) do
    if e and e.valid then
      local un = e.unit_number
      if un and un ~= agent_unit_number
        and e.type ~= "resource" and e.type ~= "tree" and e.type ~= "simple-entity"
        and e.type ~= "character"
      then
        local rec = summary[e.name]
        if not rec then
          rec = {count = 0, fueled = 0, working = 0}
          summary[e.name] = rec
        end
        rec.count = rec.count + 1
        local has_fuel = false
        if e.status == defines.entity_status.working then
          has_fuel = true
          rec.working = rec.working + 1
        else
          local finv = e.get_fuel_inventory()
          if finv and finv.valid and not finv.is_empty() then
            has_fuel = true
          else
            local ok_b, rem = pcall(function()
              return e.burner and e.burner.remaining_burning_fuel or 0
            end)
            if ok_b and rem and rem > 0 then
              has_fuel = true
            end
          end
        end
        if has_fuel then
          rec.fueled = rec.fueled + 1
        end
      end
    end
  end
  return summary
end

function obs.collect_tech_tree(force, prod_stats, max_entries)
  local limit = max_entries or 16
  local produced = (prod_stats and prod_stats.produced) or {}
  local entries = {}
  local seen = {}
  local available_techs = {}

  local function serialize_tech(tname, tech)
    if not tech or not tech.valid then return nil, false end
    local tp = tech.prototype
    local prereqs = {}
    local prereqs_met = true
    for pname, ptech in pairs(tech.prerequisites or {}) do
      prereqs[#prereqs + 1] = pname
      if not ptech.researched then
        prereqs_met = false
      end
    end
    table.sort(prereqs)

    local unlocks = {}
    for _, eff in ipairs(tp.effects or {}) do
      if eff.type == "unlock-recipe" and eff.recipe then
        unlocks[#unlocks + 1] = eff.recipe
      end
    end
    table.sort(unlocks)

    local entry = {
      name = tname,
      researched = tech.researched,
      prerequisites = prereqs,
      prereqs_met = prereqs_met,
      unlocks_recipes = unlocks
    }

    local ok_trig, trig = pcall(function() return tp.research_trigger end)
    local is_trigger = (ok_trig and trig ~= nil)
    if is_trigger then
      local item_name = nil
      if type(trig.item) == "table" then
        item_name = trig.item.name
      elseif type(trig.item) == "string" then
        item_name = trig.item
      end
      local req_count = trig.count or 1
      local trig_obj = {
        type = trig.type,
        count = req_count
      }
      if item_name then
        trig_obj.item = item_name
        if trig.type == "craft-item" then
          local done = tech.researched and req_count or math.min(req_count, produced[item_name] or 0)
          trig_obj.progress = done
        end
      end
      if trig.entity then
        trig_obj.entity = type(trig.entity) == "table" and trig.entity.name or trig.entity
      end
      entry.research_trigger = trig_obj
    else
      local ok_u, u_cnt = pcall(function() return tech.research_unit_count end)
      local ok_e, u_energy = pcall(function() return tech.research_unit_energy end)
      local ok_i, u_ings = pcall(function() return tech.research_unit_ingredients end)
      if ok_u and u_cnt then
        local ing_map = {}
        if ok_i and type(u_ings) == "table" then
          for _, ing in ipairs(u_ings) do
            if ing.name and ing.amount then
              ing_map[ing.name] = ing.amount
            end
          end
        end
        entry.research_unit = {
          count = u_cnt,
          time_s = (ok_e and u_energy) and round2(u_energy / 60.0) or 10,
          ingredients = ing_map
        }
      end
    end

    local can_start_research = (
      tech.enabled and (not tech.researched) and prereqs_met and (not is_trigger)
    )
    return entry, can_start_research
  end

  -- 1. Always include core early technologies (matching what a human checks on the T tech screen).
  for _, tname in ipairs(CORE_EARLY_TECHS) do
    local tech = force.technologies[tname]
    if tech and tech.valid and tech.enabled then
      local entry, can_start = serialize_tech(tname, tech)
      if entry then
        seen[tname] = true
        entries[#entries + 1] = entry
        if can_start then
          available_techs[#available_techs + 1] = tname
        end
      end
    end
  end

  -- 2. Also collect any other immediately available non-researched technologies.
  local extra_names = {}
  for tname, tech in pairs(force.technologies) do
    if not seen[tname] and tech and tech.valid and tech.enabled and not tech.researched then
      local ok_p = true
      for _, ptech in pairs(tech.prerequisites or {}) do
        if not ptech.researched then
          ok_p = false
          break
        end
      end
      if ok_p then
        extra_names[#extra_names + 1] = tname
      end
    end
  end
  table.sort(extra_names)
  for _, tname in ipairs(extra_names) do
    local tech = force.technologies[tname]
    local entry, can_start = serialize_tech(tname, tech)
    if can_start then
      available_techs[#available_techs + 1] = tname
    end
    if entry and #entries < limit then
      entries[#entries + 1] = entry
    end
  end

  local green_unlocked = force.technologies["logistic-science-pack"]
    and force.technologies["logistic-science-pack"].researched
  local tech_prio
  if green_unlocked then
    tech_prio = {
      ["automation"] = 1,
      ["landfill"] = 2,
      ["circuit-network"] = 3,
      ["toolbelt"] = 4,
      ["automation-2"] = 5,
      ["logistics-2"] = 6,
      ["steel-processing"] = 7,
      ["logistics"] = 8,
      ["electric-mining-drill"] = 9,
    }
  else
    tech_prio = {
      ["automation"] = 1,
      ["logistic-science-pack"] = 2,
      ["logistics"] = 3,
      ["electric-mining-drill"] = 4,
      ["steel-processing"] = 5,
    }
  end
  table.sort(available_techs, function(a, b)
    local pa = tech_prio[a] or 99
    local pb = tech_prio[b] or 99
    if pa ~= pb then return pa < pb end
    return a < b
  end)

  return entries, available_techs
end

local function scan_water_at_radius(surface, force, origin, radius)
  local tiles = surface.find_tiles_filtered{
    position = origin,
    radius = radius,
    name = WATER_TILE_NAMES
  }
  if #tiles == 0 then
    return nil
  end

  local best_d2 = math.huge
  local best_x = 0
  local best_y = 0
  local water_set = {}
  for _, tile in ipairs(tiles) do
    local p = tile.position
    water_set[p.x .. ":" .. p.y] = true
    local dx = (p.x + 0.5) - origin.x
    local dy = (p.y + 0.5) - origin.y
    local d2 = dx * dx + dy * dy
    if d2 < best_d2 then
      best_d2 = d2
      best_x = p.x + 0.5
      best_y = p.y + 0.5
    end
  end

  -- Gather candidate land tiles adjacent to water near the closest shoreline, then verify manual pump buildability.
  local max_check_d = math.sqrt(best_d2) + 20.0
  local max_check_d2 = max_check_d * max_check_d
  local land_seen = {}
  local land_candidates = {}
  local offsets = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}}

  for _, tile in ipairs(tiles) do
    local p = tile.position
    local dx = (p.x + 0.5) - origin.x
    local dy = (p.y + 0.5) - origin.y
    if dx * dx + dy * dy <= max_check_d2 then
      for _, off in ipairs(offsets) do
        local lx = p.x + off[1]
        local ly = p.y + off[2]
        local lkey = lx .. ":" .. ly
        if not water_set[lkey] and not land_seen[lkey] then
          land_seen[lkey] = true
          local ldx = (lx + 0.5) - origin.x
          local ldy = (ly + 0.5) - origin.y
          land_candidates[#land_candidates + 1] = {
            x = lx + 0.5,
            y = ly + 0.5,
            d2 = ldx * ldx + ldy * ldy
          }
        end
      end
    end
  end

  table.sort(land_candidates, function(a, b)
    if a.d2 ~= b.d2 then return a.d2 < b.d2 end
    if a.x ~= b.x then return a.x < b.x end
    return a.y < b.y
  end)

  local dir_inland_vec = {
    [defines.direction.north] = {0, 1},
    [defines.direction.south] = {0, -1},
    [defines.direction.east] = {-1, 0},
    [defines.direction.west] = {1, 0},
  }
  local raw_spots = {}
  local checked = 0
  for _, lc in ipairs(land_candidates) do
    if #raw_spots >= 12 or checked >= 96 then break end
    checked = checked + 1
    for _, dir in ipairs(CARDINAL_DIRS) do
      local ok_place = surface.can_place_entity{
        name = "offshore-pump",
        position = {x = lc.x, y = lc.y},
        direction = dir,
        force = force,
        build_check_type = defines.build_check_type.manual
      }
      if ok_place then
        local iv = dir_inland_vec[dir] or {1, 0}
        local cx = lc.x + iv[1] * 3.0
        local cy = lc.y + iv[2] * 3.0
        local obs_list = surface.find_entities_filtered{
          position = {x = cx, y = cy},
          radius = 4.0,
          type = {"tree", "simple-entity"}
        }
        local obs_cnt = 0
        for _, oe in ipairs(obs_list) do
          if oe.valid and oe.minable_flag then
            obs_cnt = obs_cnt + 1
          end
        end
        -- Check whether a flush boiler + steam-engine footprint inland is clear of water/obstacles
        local bpos, bdir, epos, edir
        if dir == defines.direction.west then
          bpos = {x = lc.x + 2.0, y = lc.y - 0.5}; bdir = defines.direction.north
          epos = {x = lc.x + 2.0, y = lc.y - 4.0}; edir = defines.direction.north
        elseif dir == defines.direction.east then
          bpos = {x = lc.x - 2.0, y = lc.y - 0.5}; bdir = defines.direction.north
          epos = {x = lc.x - 2.0, y = lc.y - 4.0}; edir = defines.direction.north
        elseif dir == defines.direction.north then
          bpos = {x = lc.x + 0.5, y = lc.y + 2.0}; bdir = defines.direction.east
          epos = {x = lc.x + 4.0, y = lc.y + 2.0}; edir = defines.direction.east
        else
          bpos = {x = lc.x + 0.5, y = lc.y - 2.0}; bdir = defines.direction.east
          epos = {x = lc.x + 4.0, y = lc.y - 2.0}; edir = defines.direction.east
        end
        local boiler_open = surface.can_place_entity{
          name = "boiler", position = bpos, direction = bdir, force = force,
          build_check_type = defines.build_check_type.manual_ghost
        }
        local engine_open = boiler_open and surface.can_place_entity{
          name = "steam-engine", position = epos, direction = edir, force = force,
          build_check_type = defines.build_check_type.manual_ghost
        }
        raw_spots[#raw_spots + 1] = {
          x = round2(lc.x),
          y = round2(lc.y),
          direction = DIR_NAMES[dir] or tostring(dir),
          distance = round2(math.sqrt(lc.d2)),
          inland_obstacles = obs_cnt,
          inland_open = (engine_open == true and obs_cnt == 0),
          _boiler_open = (boiler_open == true and obs_cnt == 0)
        }
        break
      end
    end
  end

  table.sort(raw_spots, function(a, b)
    if a.inland_open ~= b.inland_open then return a.inland_open end
    if a._boiler_open ~= b._boiler_open then return a._boiler_open end
    if a.inland_obstacles ~= b.inland_obstacles then return a.inland_obstacles < b.inland_obstacles end
    if a.distance ~= b.distance then return a.distance < b.distance end
    if a.x ~= b.x then return a.x < b.x end
    return a.y < b.y
  end)

  local spots = {}
  for i = 1, math.min(#raw_spots, 4) do
    local s = raw_spots[i]
    spots[i] = {
      x = s.x,
      y = s.y,
      direction = s.direction,
      distance = s.distance,
      inland_obstacles = s.inland_obstacles,
      inland_open = s.inland_open
    }
  end

  return {
    nearest = {x = round2(best_x), y = round2(best_y)},
    distance = round2(math.sqrt(best_d2)),
    tile_count = #tiles,
    search_radius = radius,
    shoreline_spots = spots
  }
end

function obs.collect_nearby_water(surface, force, origin, radius)
  -- Progressive scan within the generated/explored map: fast local check (<=64) first,
  -- expanding up to `radius` (default 128, and up to 160 if still unseen) so moving to
  -- distant ore patches does not lose explored shoreline candidates.
  local max_r = tonumber(radius) or 128
  if max_r <= 0 then
    return nil
  end
  local radii = {}
  if max_r > 64 then
    radii[#radii + 1] = 64
  end
  radii[#radii + 1] = max_r
  if max_r >= 96 and max_r < 160 then
    radii[#radii + 1] = 160
  end
  local fallback = nil
  for _, r in ipairs(radii) do
    local res = scan_water_at_radius(surface, force, origin, r)
    if res then
      if #(res.shoreline_spots or {}) > 0 then
        return res
      end
      fallback = fallback or res
    end
  end
  return fallback
end

function obs.collect_nearby_wood(surface, origin, radius)
  local trees = surface.find_entities_filtered{
    position = origin,
    radius = radius,
    type = "tree"
  }
  if #trees == 0 then
    return nil
  end
  local best_d2 = math.huge
  local best_x = 0
  local best_y = 0
  for _, tr in ipairs(trees) do
    if tr.valid and tr.minable_flag then
      local p = tr.position
      local dx = p.x - origin.x
      local dy = p.y - origin.y
      local d2 = dx * dx + dy * dy
      if d2 < best_d2 then
        best_d2 = d2
        best_x = p.x
        best_y = p.y
      end
    end
  end
  if best_d2 == math.huge then
    return nil
  end
  return {
    nearest = {x = round2(best_x), y = round2(best_y)},
    distance = round2(math.sqrt(best_d2)),
    tree_count = #trees
  }
end

function obs.build_state(params)
  params = params or {}
  local surface = game.surfaces[1]
  local force = game.forces.player
  local char = storage.character
  local char_valid = (char ~= nil and char.valid)

  local origin = char_valid and char.position or force.get_spawn_position(surface)
  if char_valid then
    surface = char.surface
    force = char.force
  end

  local res_radius = tonumber(params.resource_radius) or storage.config.default_resource_radius or 96
  local ent_radius = tonumber(params.entity_radius) or storage.config.default_entity_radius or 64
  local max_entities = tonumber(params.max_entities) or 100
  local include_recipes = params.include_recipes
  if include_recipes == nil then include_recipes = true end

  local agent_info = {
    initialized = char_valid,
    busy = (storage.action ~= nil),
    tick_paused = game.tick_paused,
    pause_when_idle = storage.config.pause_when_idle
  }

  if char_valid then
    local inv = char.get_main_inventory()
    local q = {}
    local cq = char.crafting_queue
    if cq then
      for _, item in ipairs(cq) do
        q[#q + 1] = {
          index = item.index,
          recipe = item.recipe,
          count = item.count,
          prerequisite = item.prerequisite
        }
      end
    end
    agent_info.unit_number = char.unit_number
    agent_info.position = {x = round2(char.position.x), y = round2(char.position.y)}
    agent_info.health = round2(char.health)
    agent_info.max_health = round2(char.max_health)
    agent_info.reach_distance = char.reach_distance
    agent_info.build_distance = char.build_distance
    agent_info.inventory = obs.inventory_to_map(inv)
    agent_info.crafting_queue = q
    agent_info.crafting_queue_size = char.crafting_queue_size
    agent_info.crafting_queue_progress = round2(char.crafting_queue_progress or 0)
  end

  if storage.action then
    agent_info.current_action = {
      action_id = storage.action.id,
      type = storage.action.type,
      started_tick = storage.action.started_tick,
      elapsed_ticks = game.tick - storage.action.started_tick
    }
  end

  local nearby_entities, total_entities = obs.collect_nearby_entities(
    surface, force, origin, ent_radius, char_valid and char.unit_number or nil, max_entities
  )

  local prod_stats = obs.collect_production_stats(force, surface)
  local tech_tree, available_technologies = obs.collect_tech_tree(force, prod_stats, 16)
  local water_radius = tonumber(params.water_radius)
  if not water_radius then
    if params.resource_radius ~= nil then
      water_radius = res_radius
    else
      water_radius = math.max(res_radius, 128)
    end
  end
  local nearby_water = obs.collect_nearby_water(surface, force, origin, water_radius)
  local nearby_wood = obs.collect_nearby_wood(surface, origin, res_radius)

  local state = {
    ok = true,
    tick = game.tick,
    surface = surface.name,
    scenario_info = obs.collect_scenario_info(surface),
    agent = agent_info,
    nearby_resources = obs.cluster_resources(surface, origin, res_radius),
    nearby_entities = nearby_entities,
    nearby_entities_total = total_entities,
    force_entity_summary = obs.collect_force_entity_summary(surface, force, char_valid and char.unit_number or nil),
    production_stats = prod_stats,
    research = {
      current = force.current_research and force.current_research.name or nil,
      progress = round2(force.research_progress or 0)
    },
    tech_tree = tech_tree,
    available_technologies = available_technologies,
    last_action_result = storage.last_action_result
  }

  if nearby_water then
    state.nearby_water = nearby_water
  end
  if nearby_wood then
    state.nearby_wood = nearby_wood
  end

  if include_recipes then
    state.available_recipes = obs.collect_available_recipes(force, char_valid and char or nil, false, nil, false)
  end

  return state
end

return obs
