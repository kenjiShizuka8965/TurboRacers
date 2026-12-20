#pragma once
// Bridge between the race and external agents (RL training through macro_sim / Python).
// Channels per external agent i (agent number, independent of grid slot):
//   car{i}.obs    [21]  9 whiskers, speed, lateral offset, heading sin/cos, curvature at 10/40/80 m,
//                       speed-vs-guide error, distance to next corner, previous throttle & steer, on-grass
//   car{i}.action [3]   throttle 0..1, steer -1..1, brake 0..1
//   car{i}.reward [1]   reward for the last step
//   car{i}.done   [1]   1 when the episode ended for this car
// plus race.info [4]: race time, phase, track length, guide speed at the car 0 position.
#include "Components.hpp"
#include "GameState.hpp"
#include "macro/core/Module.hpp"

namespace turbo {

inline constexpr std::size_t kObservationSize = 21;
/// Whisker ray directions relative to the heading (rad) and their length (m): observations 0..8.
inline constexpr float kWhiskerAngles[9] = {-1.5708f, -1.0472f, -0.6109f, -0.2618f, 0.0f, 0.2618f, 0.6109f, 1.0472f, 1.5708f};
inline constexpr float kWhiskerLength = 60.0f;
inline constexpr std::size_t kActionSize = 3;

CarControls ReadExternalControls(macro::EngineContext& ctx, std::uint8_t agentIndex);
void UpdateRlChannels(macro::EngineContext& ctx, GameState& state, macro::World& world, const macro::FrameTime& time);
/// Fills one observation vector (also usable by in-game debugging/telemetry).
void BuildObservation(GameState& state, macro::IPhysicsWorld& physics, const Car& car, const macro::Transform2D& pose,
                      macro::Vec2 velocity, const RlAgent& agent, std::span<float> out);

} // namespace turbo
