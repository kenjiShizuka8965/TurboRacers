#include "RlBridge.hpp"
#include <algorithm>
#include <cmath>
#include "macro/core/Format.hpp"
#include "AiDriver.hpp"
#include "CarPhysics.hpp"
#include "macro/physics/PhysicsComponents.hpp"

namespace turbo {

using namespace macro;

namespace {
std::string Channel(std::uint8_t agentIndex, const char* suffix) { return Format("car{}.{}", agentIndex, suffix); }
} // namespace

CarControls ReadExternalControls(EngineContext& ctx, std::uint8_t agentIndex) {
    CarControls c;
    const auto a = ctx.channels->Get(Channel(agentIndex, "action"));
    // External input: NaN/inf would pass std::clamp unchanged and poison the physics.
    auto safe = [](float v, float lo, float hi) { return std::isfinite(v) ? std::clamp(v, lo, hi) : 0.0f; };
    if (a.size() >= 2) {
        c.throttle = safe(a[0], 0.0f, 1.0f);
        c.steer = safe(a[1], -1.0f, 1.0f);
    }
    if (a.size() >= 3) { c.brake = safe(a[2], 0.0f, 1.0f); }
    return c;
}

void BuildObservation(GameState& state, IPhysicsWorld& physics, const Car& car, const Transform2D& pose, Vec2 velocity,
                      const RlAgent& agent, std::span<float> o) {
    const Track& track = state.track;
    const Vec2 nose = pose.position + pose.Forward() * 2.3f;
    for (int i = 0; i < 9; ++i) { o[static_cast<std::size_t>(i)] = CastWhisker(physics, nose, pose.rotation + kWhiskerAngles[i], kWhiskerLength); }
    const float speed = velocity.Length();
    const TrackSample& here = track.At(car.trackIndex);
    const float headingError = WrapAngle(pose.rotation - here.tangent.Angle());
    o[9] = speed / 80.0f;
    o[10] = std::clamp(car.lateral / track.Params().roadHalfWidth, -3.0f, 3.0f);
    o[11] = std::sin(headingError);
    o[12] = std::cos(headingError);
    o[13] = track.CurvatureAhead(car.distanceOnLap + 10.0f, 10.0f) * 40.0f;
    o[14] = track.CurvatureAhead(car.distanceOnLap + 40.0f, 20.0f) * 40.0f;
    o[15] = track.CurvatureAhead(car.distanceOnLap + 80.0f, 30.0f) * 40.0f;
    o[16] = (here.targetSpeed - speed) / 80.0f;
    float cornerDistance = 300.0f;
    for (float d = 0.0f; d < 300.0f; d += track.Params().sampleSpacing) {
        if (std::abs(track.SampleAtDistance(car.distanceOnLap + d).curvature) > 1.0f / 60.0f) { cornerDistance = d; break; }
    }
    o[17] = cornerDistance / 300.0f;
    o[18] = agent.lastThrottle;
    o[19] = agent.lastSteer;
    o[20] = car.onGrass ? 1.0f : 0.0f;
}

void UpdateRlChannels(EngineContext& ctx, GameState& state, World& world, const FrameTime& time) {
    IPhysicsWorld* physics = ctx.services->Get<IPhysicsWorld>();
    const RaceState* race = world.GetResource<RaceState>();
    if (!physics || !race) { return; }
    auto info = ctx.channels->Define("race.info", 4);
    info[0] = race->raceTime;
    info[1] = static_cast<float>(race->phase);
    info[2] = state.track.Length();

    // Telemetry for every car: [raceDistance, speed, lateral, place, lap, onGrass, guideSpeed, curvature] x carCount
    constexpr std::size_t kStride = 14;
    auto telemetry = ctx.channels->Define("cars.state", static_cast<std::size_t>(race->carCount) * kStride);
    world.Each<Car>([&](Entity e, Car& car) {
        const std::size_t o = static_cast<std::size_t>(car.index) * kStride;
        if (o + kStride > telemetry.size()) { return; }
        telemetry[o + 6] = state.track.At(car.trackIndex).targetSpeed;
        telemetry[o + 7] = state.track.At(car.trackIndex).curvature;
        if (const AiDriver* ai = world.Get<AiDriver>(e)) {
            telemetry[o + 8] = ai->debugAlpha;
            telemetry[o + 9] = ai->debugBeta;
            telemetry[o + 10] = ai->debugTargetSpeed;
        }
        if (const CarControls* c = world.Get<CarControls>(e)) {
            telemetry[o + 11] = c->steer;
            telemetry[o + 12] = c->throttle - c->brake;
        }
        telemetry[o + 13] = car.steerAngle;
        telemetry[o + 0] = car.raceDistance;
        telemetry[o + 1] = car.speed;
        telemetry[o + 2] = car.lateral;
        telemetry[o + 3] = car.place;
        telemetry[o + 4] = static_cast<float>(car.lap);
        telemetry[o + 5] = car.onGrass ? 1.0f : 0.0f;
    });

    world.Each<Car, RlAgent, RigidBody, CarControls>([&](Entity e, Car& car, RlAgent& agent, RigidBody& rb, CarControls& controls) {
        auto obs = ctx.channels->Define(Channel(agent.index, "obs"), kObservationSize);
        auto reward = ctx.channels->Define(Channel(agent.index, "reward"), 1);
        auto done = ctx.channels->Define(Channel(agent.index, "done"), 1);
        if (ctx.channels->Get(Channel(agent.index, "action")).empty()) { ctx.channels->Define(Channel(agent.index, "action"), kActionSize); }

        const Transform2D pose = physics->GetTransform(rb.body);
        const Vec2 velocity = physics->GetLinearVelocity(rb.body);
        BuildObservation(state, *physics, car, pose, velocity, agent, obs);
        // Expert demonstration: what the steering-behaviour AI would do in this exact state.
        if (AiDriver* expertAi = world.Get<AiDriver>(e); expertAi && world.Get<CarSpec>(e)) {
            const AiContext actx{state.track, *physics, world, time.fixedDeltaTime};
            const CarControls ex = ComputeAiControls(actx, e, car, *expertAi, *world.Get<CarSpec>(e), pose, velocity);
            auto expert = ctx.channels->Define(Channel(agent.index, "expert"), kActionSize);
            expert[0] = ex.throttle;
            expert[1] = ex.steer;
            expert[2] = ex.brake;
        }
        // Debug/telemetry for tooling: x, y, heading, vx, vy, yaw rate, wheel angle, slip
        auto dbg = ctx.channels->Define(Channel(agent.index, "debug"), 8);
        dbg[0] = pose.position.x; dbg[1] = pose.position.y; dbg[2] = pose.rotation;
        dbg[3] = velocity.x; dbg[4] = velocity.y; dbg[5] = physics->GetAngularVelocity(rb.body);
        dbg[6] = car.steerAngle; dbg[7] = car.slip;

        // Reward: progress along the track, staying near the guide speed, on the road, off the walls.
        const float progress = car.raceDistance - agent.previousRaceDistance;
        const float speed = velocity.Length();
        const float guide = std::max(state.track.At(car.trackIndex).targetSpeed, 1.0f);
        float r = progress * 0.05f;
        r += 0.02f * (1.0f - std::min(std::abs(speed - guide) / guide, 1.0f));
        if (car.onGrass) { r -= 0.03f; }
        if (car.wallHitTimer > 0.55f) { r -= 0.5f; } // first frames after an impact
        r -= 0.01f * std::abs(controls.steer - agent.lastSteer);
        reward[0] = r;
        agent.episodeReward += r;
        agent.previousRaceDistance = car.raceDistance;
        agent.stepsSinceProgress = progress > 0.05f ? 0u : agent.stepsSinceProgress + 1u;
        agent.lastThrottle = controls.throttle - controls.brake;
        agent.lastSteer = controls.steer;

        const auto stuckLimit = static_cast<std::uint32_t>(8.0f / time.fixedDeltaTime);
        agent.done = agent.done || car.finished || agent.stepsSinceProgress > stuckLimit || car.wrongWayTimer > 4.0f;
        done[0] = agent.done ? 1.0f : 0.0f;
    });
}

} // namespace turbo
