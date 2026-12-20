#pragma once
// Top-down vehicle dynamics: a four-wheel model (per-tyre load, slip and friction circle), computed by the game
// and applied as forces through the engine's IPhysicsWorld (Box2D integrates and resolves contacts).
#include "Components.hpp"
#include "Track.hpp"
#include "macro/physics/IPhysicsWorld.hpp"

namespace turbo {

struct SurfaceInfo {
    float gripScale = 1.0f;
    float resistanceScale = 1.0f;
};

/// Grass: about half the grip and much more rolling resistance - slows the car and makes it slide.
inline SurfaceInfo SurfaceAt(const Track& track, float lateral) {
    if (std::abs(lateral) <= track.Params().roadHalfWidth + 0.3f) { return {}; }
    return SurfaceInfo{0.55f, 9.0f};
}

/// Integrates steering and the gearbox, and applies per-tyre, engine, brake and drag forces for one fixed step.
void StepCarDynamics(macro::IPhysicsWorld& physics, macro::BodyId body, const CarSpec& spec, const CarControls& controls,
                     const SurfaceInfo& surface, Car& car, float dt);

/// Creates the Box2D body + collider for a car at a pose.
macro::BodyId CreateCarBody(macro::IPhysicsWorld& physics, const CarSpec& spec, const macro::Transform2D& pose, macro::Entity entity);

inline constexpr std::uint64_t kCarCategory = 1ull << 1;
inline constexpr std::uint64_t kWallCategory = 1ull << 2;

} // namespace turbo
