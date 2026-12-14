-- Loaded only by the per-run copy of the base scenario, in its own Lua context.
-- No scenario storage or rules are changed.
remote.add_interface("clef2_scenario", {
  read = function()
    local wave = storage.wave_defense
    if wave then
      local phases = {"in_round", "preview", "defeat", "victory"}
      return {
        source_scenario = "base/wave-defense",
        phase = phases[wave.state] or "unknown",
        objective = "protect_silo_and_launch_rocket_or_clear_spawners",
        battle_surface = wave.surface and wave.surface.valid and wave.surface.name or nil,
        day = wave.day_number,
        next_wave_tick = wave.wave_tick,
        remaining_ticks = wave.wave_tick and math.max(0, wave.wave_tick - game.tick) or nil
      }
    end

    local active = storage.level_started_at and levels[storage.level]
    return {
      source_scenario = "base/supply",
      phase = game.finished and "finished" or (active and "in_progress" or "initializing"),
      objective = "deliver_items",
      level = storage.level,
      points = storage.points,
      required = storage.required,
      delivered = storage.accumulated,
      started_tick = storage.level_started_at,
      remaining_ticks = active and math.max(0, math.ceil(get_time_left())) or nil
    }
  end
})
