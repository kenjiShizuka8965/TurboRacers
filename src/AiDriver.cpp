#include "AiDriver.hpp"
#include <algorithm>
#include <cmath>
#include "CarPhysics.hpp"
#include "macro/core/Components.hpp"
#include "macro/physics/PhysicsComponents.hpp"

namespace turbo {

using macro::Vec2;

float CastWhisker(macro::IPhysicsWorld& physics, Vec2 origin, float angle, float length) {
    macro::CollisionFilter filter;
    filter.category = ~0ull;
    filter.mask = kCarCategory | kWallCategory;
    const auto hit = physics.RayCast(origin, Vec2::FromAngle(angle) * length, filter);
    return hit ? hit->fraction : 1.0f;
}

CarControls ComputeAiControls(const AiContext& ctx, macro::Entity self, const Car& car, AiDriver& ai, const CarSpec& spec,
                              const macro::Transform2D& pose, Vec2 velocity) {
    CarControls out;
    const Track& track = ctx.track;
    const float speed = velocity.Length();
    const float heading = pose.rotation;
    const float halfWidth = track.Params().roadHalfWidth;
    const Vec2 forward = pose.Forward();

    // --- Flee / recover: reverse away from whatever we are stuck against, steering towards the track.
    if (ai.reverseTimer > 0.0f) {
        ai.reverseTimer -= ctx.dt;
        out.brake = 1.0f; // holding the brake at a standstill engages reverse
        const TrackSample& here = track.At(car.trackIndex);
        const float err = macro::WrapAngle(here.tangent.Angle() - heading);
        out.steer = err > 0 ? 1.0f : -1.0f; // reversing: opposite lock swings the nose back to the track direction
        return out;
    }
    ai.stuckTimer = (speed < 1.5f && car.raceDistance > -50.0f) ? ai.stuckTimer + ctx.dt : 0.0f;
    if (ai.stuckTimer > 1.5f) { ai.stuckTimer = 0.0f; ai.reverseTimer = 1.0f + spec.gearChangeDelay; } // reverse engages after the gearbox delay

    // --- Racing line (path following target): drift to the inside of the coming corner.
    const float lookAhead = std::clamp(6.0f + speed * 0.45f, 6.0f, 30.0f);
    const float curvatureAhead = track.CurvatureAhead(car.distanceOnLap + speed * 0.6f, 25.0f);
    float lineOffset = std::clamp(curvatureAhead * 25.0f, -0.45f, 0.45f) * halfWidth + ai.lineOffset;

    // --- Wander: slow, smooth lateral variation so cars do not follow identical lines.
    ai.wanderPhase += ctx.dt * 0.08f;
    lineOffset += std::sin(ai.wanderPhase * macro::kTau) * ai.wanderStrength;

    // --- Separation + obstacle avoidance against *cars* only (walls are handled by path following).
    float avoid = 0.0f;
    float blockedSpeed = 1e9f;
    float passSide = 0.0f; // +1 / -1 when committed to pass a stationary obstacle
    ctx.world.Each<Car, macro::WorldTransform>([&](macro::Entity other, Car& oc, macro::WorldTransform& wt) {
        if (other == self) { return; }
        const Vec2 d = wt.value.position - pose.position;
        const float along = d.Dot(forward);
        const float side = d.Dot(forward.Perp());
        if (along < -3.0f || along > ai.avoidRange) { return; }  // only cars alongside or ahead
        if (std::abs(side) > 4.5f) { return; }
        // Push away laterally, stronger when close; pick the side with more room on the track.
        const float urgency = 1.0f - std::clamp(along / ai.avoidRange, 0.0f, 1.0f);
        const float roomLeft = halfWidth - car.lateral, roomRight = halfWidth + car.lateral;
        const float dir = std::abs(side) > 0.8f ? (side > 0 ? -1.0f : 1.0f) : (roomLeft > roomRight ? 1.0f : -1.0f);
        avoid += dir * urgency * (2.5f + 1.5f * ai.aggression);
        if (along > 0.0f && std::abs(side) < 2.4f) {
            if (std::abs(oc.speed) < 4.0f) {
                // Stationary car ahead (crashed, parked, waiting player): a static obstacle. Commit to the
                // freer side early and keep crawling past it instead of queueing behind it.
                passSide = roomLeft > roomRight ? 1.0f : -1.0f;
                blockedSpeed = std::min(blockedSpeed, along < 2.0f ? 0.0f : std::clamp(along * 0.6f, 3.0f, 12.0f));
            } else {
                // Moving car ahead: cautious drivers follow it; everyone brakes when a collision is imminent,
                // but keeps a crawl so avoidance can still steer round (no deadlock).
                const float closing = speed - oc.speed;
                const bool imminent = along < 6.0f + std::max(closing, 0.0f) * 0.9f;
                const float floor = along < 4.5f ? 0.0f : 3.0f;
                if (ai.aggression < 0.5f || imminent) { blockedSpeed = std::min(blockedSpeed, std::max(oc.speed - 1.0f, floor)); }
            }
        }
    });
    lineOffset += avoid; // at every speed: a car crawling behind a stopped one must still steer round it
    if (passSide != 0.0f) { lineOffset = passSide * halfWidth * 0.6f; }
    lineOffset = std::clamp(lineOffset, -halfWidth * 0.65f, halfWidth * 0.65f);

    // --- Path following / seek: Stanley-style tracker on the racing line (stable at any speed and
    //     orientation; if the car is sideways or backwards the heading term turns it round).
    const float wheelbase = spec.cgToFront + spec.cgToRear;
    const bool offRoad = std::abs(car.lateral) > halfWidth;
    const float preview = std::max(2.0f, speed * 0.25f);                    // reaction / actuator delay
    const TrackSample& ahead = track.SampleAtDistance(car.distanceOnLap + preview);
    const float feedForward = std::atan(wheelbase * track.CurvatureAhead(car.distanceOnLap + preview, 6.0f));
    const float headingError = macro::WrapAngle(ahead.tangent.Angle() - heading);   // + = need to turn left
    const float crossTrack = lineOffset - car.lateral;                               // + = need to move left
    const float kCross = offRoad ? 0.6f : 0.35f;
    float wheelAngle = feedForward + headingError + std::atan2(kCross * crossTrack, speed + 2.0f);
    const float alpha = headingError; // exported for telemetry
    const float steerAuthority = spec.maxSteer / (1.0f + speed * 0.04f); // the car model limits lock at speed
    float steer = -wheelAngle / steerAuthority;
    if (std::abs(headingError) > macro::kPi * 0.6f && speed < 3.0f) { steer = headingError > 0 ? -1.0f : 1.0f; }

    // --- Counter-steer only in a real slide: some body slip is normal while cornering.
    if (speed > 6.0f) {
        const float beta = macro::WrapAngle(velocity.Angle() - heading);
        constexpr float kNormalSlip = 0.10f;
        if (std::abs(beta) > kNormalSlip && std::abs(beta) < macro::kPi * 0.5f) {
            steer += -(beta - std::copysign(kNormalSlip, beta)) * 0.5f / steerAuthority;
        }
    }
    out.steer = std::clamp(steer, -1.0f, 1.0f);

    // --- Arrive: follow the lap speed profile (already contains braking zones), anticipating by reaction time.
    float targetSpeed = track.SampleAtDistance(car.distanceOnLap + speed * 0.35f).targetSpeed * ai.skill;
    if (offRoad) { targetSpeed = std::min(targetSpeed, 18.0f); }
    if (blockedSpeed < 1e8f) { targetSpeed = std::min(targetSpeed, blockedSpeed); }
    // Badly misaligned (after a spin): slow down until the nose points down the track again.
    if (std::abs(alpha) > 0.8f) { targetSpeed = std::min(targetSpeed, 8.0f); }

    ai.debugAlpha = alpha;
    ai.debugBeta = speed > 1.0f ? macro::WrapAngle(velocity.Angle() - heading) : 0.0f;
    ai.debugTargetSpeed = targetSpeed;
    const float error = targetSpeed - speed;
    if (error > 0.0f) {
        out.throttle = std::clamp(0.3f + error * 0.35f, 0.0f, 1.0f);
    } else {
        out.brake = std::clamp(-error * 0.35f, 0.0f, 1.0f);
        out.throttle = out.brake < 0.05f ? 0.3f : 0.0f;
        // Never rest on the brake at a standstill: held there, it engages reverse.
        if (std::abs(car.speed) < 1.0f) { out.brake = 0.0f; }
    }
    return out;
}

} // namespace turbo
