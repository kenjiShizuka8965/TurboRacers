#pragma once
#include "Components.hpp"
#include "GameState.hpp"
#include "macro/core/Module.hpp"

namespace turbo {

/// Builds a fresh race (track, walls, grid, cars) for `seed`. Assumes an empty world.
void BuildRace(macro::EngineContext& ctx, GameState& state, std::uint64_t seed);
/// Registers every game system with the scheduler (called on load AND on hot reload).
void RegisterGameSystems(macro::EngineContext& ctx);
/// Defines player input actions (keyboard / mouse yoke / gamepad).
void DefinePlayerActions(macro::EngineContext& ctx);

/// Optional configuration written by external code into the "game.config" channel before reset:
/// [carCount, laps, externalCars, playerControlled(0/1), neuralCars(-1 = default), firstExternalSlot, mode(0 sim, 1 arcade)]
struct RaceConfig {
    int carCount = 6;
    int laps = 3;
    int externalCars = 0;
    bool hasPlayer = true;
    int neuralCars = 2; ///< opponents driven by the trained network (if the model asset exists)
    int firstExternalSlot = 0; ///< grid slot of the first external agent (training randomises it)
    int mode = -1;             ///< -1 = as chosen in the menu, 0 = sim, 1 = arcade
};
RaceConfig ReadRaceConfig(macro::EngineContext& ctx);

} // namespace turbo
