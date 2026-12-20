#pragma once
// AI drivers built from classic steering behaviours (Reynolds), combined into a desired heading and
// speed, then converted into the *same* CarControls a human produces (throttle/brake/steer).
//   Path following  - seek a "carrot" on the racing line a speed-dependent distance ahead
//   Arrive          - match the track's speed profile, braking before corners
//   Separation      - keep lateral distance from nearby cars
//   Obstacle avoid  - whisker ray casts; steer into the freer side to overtake / avoid walls
//   Wander          - small smooth lateral noise so cars do not drive identical lines
//   Flee/recover    - reverse out when stuck against a wall
#include "Components.hpp"
#include "Track.hpp"
#include "macro/core/Ecs.hpp"
#include "macro/physics/IPhysicsWorld.hpp"

namespace turbo {

struct AiContext {
    const Track& track;
    macro::IPhysicsWorld& physics;
    macro::World& world;
    float dt;
};

CarControls ComputeAiControls(const AiContext& ctx, macro::Entity self, const Car& car, AiDriver& ai, const CarSpec& spec,
                              const macro::Transform2D& pose, macro::Vec2 velocity);

/// Shared whisker sensor (AI obstacle avoidance and RL observations). Returns hit fraction 0..1 (1 = clear).
float CastWhisker(macro::IPhysicsWorld& physics, macro::Vec2 origin, float angle, float length);

} // namespace turbo
