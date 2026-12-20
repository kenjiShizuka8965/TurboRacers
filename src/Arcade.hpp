#pragma once
// Arcade mode: forgiving handling, item crates, weapons, health and lives (the coursework demo's gameplay).
// Everything is ordinary ECS data (Components.hpp) driven by systems and physics events:
//   crates and oil slicks are Box2D sensors       -> TriggerEnterEvent
//   rockets and seekers are bullet bodies          -> CollisionEnterEvent (cars, walls)
//   taken crates, spent projectiles, wrecked cars  -> World::DestroyDeferred (removed at the end of the frame)
#include "CarPhysics.hpp"
#include "Components.hpp"
#include "GameState.hpp"
#include "macro/core/Module.hpp"

namespace turbo {

/// Handling for arcade mode: more grip, more power, stronger brakes, no wait before reverse.
CarSpec ArcadeSpec();
/// Grass slows the car less in arcade mode.
SurfaceInfo ArcadeSurface(SurfaceInfo sim);

/// Adds the arcade parts to a freshly built race: crates on the track, ArcadeCar on every car.
void SetupArcadeRace(macro::EngineContext& ctx, GameState& state, macro::World& world);

/// Systems (fixed step) and physics-event handlers. Registered for every race; they do nothing in sim mode.
void RegisterArcadeSystems(macro::EngineContext& ctx);

/// Display name of an item (HUD).
const char* ItemName(ItemKind item);

inline constexpr std::uint64_t kProjectileCategory = 1ull << 3;
inline constexpr std::uint64_t kPickupCategory = 1ull << 4;

} // namespace turbo
