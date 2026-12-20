#include "CarPhysics.hpp"
#include <algorithm>
#include <cmath>
#include <utility>

namespace turbo {

using macro::Vec2;

macro::BodyId CreateCarBody(macro::IPhysicsWorld& physics, const CarSpec& spec, const macro::Transform2D& pose, macro::Entity entity) {
    macro::BodyDesc bd;
    bd.type = macro::BodyType::Dynamic;
    bd.position = pose.position;
    bd.angle = pose.rotation;
    bd.entity = entity;
    bd.linearDamping = 0.0f;
    bd.angularDamping = 0.5f;
    bd.bullet = true;
    const macro::BodyId body = physics.CreateBody(bd);
    macro::ShapeDesc sd;
    sd.kind = macro::ShapeKind::Box;
    sd.halfExtents = {spec.length * 0.5f, spec.width * 0.5f}; // local +X is the car's forward axis
    sd.density = spec.mass / (spec.length * spec.width);
    sd.friction = 0.3f;
    sd.restitution = 0.15f;
    sd.filter.category = kCarCategory;
    physics.AddShape(body, sd);
    return body;
}

namespace {

/// One tyre's contact patch, in the car's local frame (x forward, y left).
struct Wheel {
    Vec2 local;
    bool front;
    bool driven;
};

/// Gear logic: brake at a standstill engages reverse after a short hold (so a tap of the brake
/// never sends you backwards); throttle at a standstill selects drive again.
/// Returns the pedal values the drivetrain sees: (drive, brake), drive < 0 means reverse.
std::pair<float, float> SelectGear(const CarSpec& spec, const CarControls& c, Car& car, float vLong, float dt) {
    const bool stopped = std::abs(vLong) < 0.6f;
    if (!car.reverseGear) {
        const bool wantsReverse = stopped && c.brake > 0.1f && c.throttle < 0.1f;
        car.gearTimer = wantsReverse ? car.gearTimer + dt : 0.0f;
        if (car.gearTimer >= spec.gearChangeDelay) { car.reverseGear = true; car.gearTimer = 0.0f; }
    } else {
        const bool wantsDrive = stopped && c.throttle > 0.1f && c.brake < 0.1f;
        car.gearTimer = wantsDrive ? car.gearTimer + dt : 0.0f;
        if (car.gearTimer >= 0.12f) { car.reverseGear = false; car.gearTimer = 0.0f; }
    }
    if (car.reverseGear) { return {-c.brake, c.throttle}; } // pedals swap roles in reverse
    return {c.throttle, c.brake};
}

} // namespace

// Four-wheel model. Every tyre has its own contact point, velocity, vertical load and grip limit:
//  - the tyre's velocity comes from the body's linear AND angular velocity at that point, so a car
//    that is not rolling produces no tyre forces - steering a parked car does nothing;
//  - lateral force follows the slip angle (linear, then saturating at mu * load);
//  - longitudinal force is drive (rear wheels) + brakes (front-biased) + rolling resistance;
//  - drive/brake and cornering share one friction circle per tyre, so braking or flooring it in a
//    corner costs cornering grip (understeer on the brakes, power oversteer on the throttle);
//  - loads shift with acceleration (front on the brakes, outside in corners).
// Each force is applied at its contact patch; Box2D turns the off-centre forces into yaw.
void StepCarDynamics(macro::IPhysicsWorld& physics, macro::BodyId body, const CarSpec& spec, const CarControls& c,
                     const SurfaceInfo& surface, Car& car, float dt) {
    if (!physics.IsValid(body)) { return; }
    constexpr float g = 9.81f;
    const macro::Transform2D pose = physics.GetTransform(body);
    const Vec2 forward = pose.Forward();
    const Vec2 left = forward.Perp();
    const Vec2 velocity = physics.GetLinearVelocity(body);
    const float vLong = velocity.Dot(forward);
    const float speed = velocity.Length();

    // Body-frame acceleration (smoothed, clamped against collision spikes) for load transfer.
    if (dt > 0.0f) {
        const Vec2 a = (velocity - car.lastVelocity) / dt;
        const float k = std::min(1.0f, dt / 0.06f);
        car.accelLong += (std::clamp(a.Dot(forward), -2.0f * g, 2.0f * g) - car.accelLong) * k;
        car.accelLat += (std::clamp(a.Dot(left), -2.0f * g, 2.0f * g) - car.accelLat) * k;
    }
    car.lastVelocity = velocity;

    // Steering: rate-limited, and reduced at speed (real cars need less lock at 200 km/h).
    const float speedFactor = 1.0f / (1.0f + speed * 0.04f);
    const float targetSteer = -c.steer * spec.maxSteer * speedFactor; // +steer = right = negative angle
    car.steerAngle = macro::MoveTowards(car.steerAngle, targetSteer, 2.5f * dt);

    const auto [drive, brake] = SelectGear(spec, c, car, vLong, dt);

    const float wheelbase = spec.cgToFront + spec.cgToRear;
    const float weight = spec.mass * g;
    const float mu = spec.grip * surface.gripScale;
    const float h = spec.cgHeight;
    // Load transfer: braking moves load forward, cornering moves it to the outside wheels.
    const float transferLong = spec.mass * car.accelLong * h / wheelbase;          // + = onto the rear
    const float transferLat = spec.mass * car.accelLat * h / (2.0f * spec.trackHalfWidth); // + = onto the right

    const Wheel wheels[4] = {
        {{spec.cgToFront, spec.trackHalfWidth}, true, false},   // front left
        {{spec.cgToFront, -spec.trackHalfWidth}, true, false},  // front right
        {{-spec.cgToRear, spec.trackHalfWidth}, false, true},   // rear left
        {{-spec.cgToRear, -spec.trackHalfWidth}, false, true},  // rear right
    };

    // Engine force (shared by the two driven wheels) falls off towards top speed.
    float engine = 0.0f;
    if (drive > 0.0f) { engine = drive * spec.engineForce * std::clamp(1.0f - vLong / spec.topSpeed, 0.0f, 1.0f); }
    if (drive < 0.0f) { engine = drive * spec.engineForce * 0.45f * std::clamp(1.0f + vLong / spec.reverseSpeed, 0.0f, 1.0f); }

    float worstSlip = 0.0f;
    for (const Wheel& w : wheels) {
        const float staticLoad = 0.5f * weight * (w.front ? spec.cgToRear : spec.cgToFront) / wheelbase;
        const float load = std::max(0.15f * staticLoad,
                                    staticLoad + (w.front ? -0.5f : 0.5f) * transferLong + (w.local.y > 0 ? -0.5f : 0.5f) * transferLat);

        const Vec2 point = pose.position + forward * w.local.x + left * w.local.y;
        // Simple Ackermann: the inside front wheel turns a little more than the outside one.
        float angle = 0.0f;
        if (w.front) {
            const bool inside = (car.steerAngle > 0.0f) == (w.local.y > 0.0f);
            angle = car.steerAngle * (inside ? 1.12f : 0.9f);
        }
        const Vec2 wheelFwd = forward.Rotated(angle);
        const Vec2 wheelLeft = wheelFwd.Perp();
        const Vec2 v = physics.GetVelocityAtPoint(body, point);
        const float vx = v.Dot(wheelFwd);
        const float vy = v.Dot(wheelLeft);

        const bool locked = c.handbrake && !w.front;
        const float wheelMu = locked ? mu * 0.7f : mu;
        const float maxForce = wheelMu * load;

        // Lateral: slip angle -> force. Below ~1.5 m/s the angle is measured against a floor speed,
        // which turns it into smooth sideways damping; with no sideways motion there is no force.
        const float slipAngle = std::atan2(vy, std::max(std::abs(vx), 1.5f));
        const float stiffness = (w.front ? spec.corneringFront : spec.corneringRear) * load;
        float fy = -stiffness * slipAngle * (locked ? 0.35f : 1.0f);

        // Longitudinal. Brakes and the locked handbrake oppose rolling; near zero speed they are
        // regularised so a held brake parks the car instead of jittering.
        const float rollSign = std::clamp(vx / 0.4f, -1.0f, 1.0f);
        float fx = 0.0f;
        if (w.driven && !locked) { fx += 0.5f * engine; }
        const float brakeShare = w.front ? spec.brakeBiasFront : 1.0f - spec.brakeBiasFront;
        fx -= 0.5f * brake * spec.brakeForce * brakeShare * rollSign;
        if (locked) { fx -= maxForce * rollSign; }
        fx -= 0.25f * spec.rollingResistance * surface.resistanceScale * vx;

        // Friction circle: drive/brake and cornering share the tyre's grip.
        const float demand = std::sqrt(fx * fx + fy * fy);
        worstSlip = std::max(worstSlip, demand / std::max(maxForce, 1.0f));
        if (demand > maxForce) {
            const float k = maxForce / demand;
            fx *= k;
            fy *= k;
        }
        physics.ApplyForce(body, wheelFwd * fx + wheelLeft * fy, point);
    }

    physics.ApplyForceToCenter(body, forward * (-spec.drag * vLong * std::abs(vLong)));

    car.speed = vLong;
    car.slip = speed > 4.0f ? macro::Clamp01((worstSlip - 0.85f) * 6.0f + (c.handbrake ? 0.5f : 0.0f)) : 0.0f;
}

} // namespace turbo
