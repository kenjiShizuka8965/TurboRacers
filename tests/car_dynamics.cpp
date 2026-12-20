// Vehicle-dynamics test bench: drives one car in an empty Box2D world (no walls, no grass) and
// prints acceleration, top speed, braking distance and steady-state cornering (skidpad) figures.
// Used to keep the track speed profile (grip assumption) and the AI consistent with the car model.
#include <cmath>
#include <cstdio>
#include "../src/CarPhysics.hpp"

using namespace macro;
using namespace turbo;

namespace {
constexpr float kDt = 1.0f / 120.0f;

struct Bench {
    std::unique_ptr<IPhysicsWorld> world = CreateDefaultPhysicsWorld();
    CarSpec spec;
    Car car;
    BodyId body;
    Bench() {
        world->Initialize(PhysicsWorldDesc{});
        body = CreateCarBody(*world, spec, Transform2D{}, Entity{});
    }
    void Step(const CarControls& c) {
        StepCarDynamics(*world, body, spec, c, SurfaceInfo{}, car, kDt);
        world->Step(kDt);
    }
    float Speed() const { return world->GetLinearVelocity(body).Length(); }
    CarControls Cruise(float target, float steer) const {
        CarControls c;
        const float v = Speed();
        c.throttle = std::clamp((target - v) * 0.6f + 0.35f, 0.0f, 1.0f);
        c.brake = std::clamp((v - target) * 0.6f, 0.0f, 1.0f);
        c.steer = steer;
        return c;
    }
};
} // namespace

int main() {
    {   // acceleration + top speed
        Bench b;
        float t = 0, t100 = -1;
        for (; t < 60.0f; t += kDt) {
            b.Step(CarControls{1.0f, 0.0f, 0.0f, false});
            if (t100 < 0 && b.Speed() * 3.6f >= 100.0f) { t100 = t; }
        }
        std::printf("0-100 km/h: %.2f s   top speed after 60 s: %.0f km/h\n", t100, b.Speed() * 3.6f);
    }
    {   // braking 100 -> 0
        Bench b;
        while (b.Speed() < 100.0f / 3.6f) { b.Step(CarControls{1.0f, 0.0f, 0.0f, false}); }
        const Vec2 start = b.world->GetTransform(b.body).position;
        while (b.Speed() > 0.5f) { b.Step(CarControls{0.0f, 1.0f, 0.0f, false}); }
        std::printf("100-0 km/h braking distance: %.1f m\n", Vec2::Distance(start, b.world->GetTransform(b.body).position));
    }
    {   // parked: full lock + brake must not rotate the car (tyres only push when they roll)
        Bench b;
        for (float t = 0; t < 2.0f; t += kDt) { b.Step(CarControls{0.0f, 0.0f, 1.0f, false}); }
        for (float t = 0; t < 0.3f; t += kDt) { b.Step(CarControls{0.0f, 1.0f, 1.0f, false}); }
        const float yaw = b.world->GetTransform(b.body).rotation;
        std::printf("parked, full lock 2 s then brake 0.3 s: yaw %.4f rad, moved %.3f m, reverse gear %s\n", yaw,
                    b.world->GetTransform(b.body).position.Length(), b.car.reverseGear ? "yes" : "no");
    }
    {   // brake tap at standstill stays in drive; holding it engages reverse after the delay
        Bench b;
        for (float t = 0; t < 0.2f; t += kDt) { b.Step(CarControls{0.0f, 1.0f, 0.0f, false}); }
        const bool afterTap = b.car.reverseGear;
        for (float t = 0; t < 3.0f; t += kDt) { b.Step(CarControls{0.0f, 1.0f, 0.0f, false}); }
        std::printf("brake 0.2 s at rest -> reverse %s; held 3.2 s -> reverse %s, speed %.1f m/s\n", afterTap ? "yes" : "no",
                    b.car.reverseGear ? "yes" : "no", b.car.speed);
        for (float t = 0; t < 3.0f; t += kDt) { b.Step(CarControls{1.0f, 0.0f, 0.0f, false}); }
        std::printf("then throttle 3 s -> reverse %s, speed %.1f m/s\n", b.car.reverseGear ? "yes" : "no", b.car.speed);
    }
    {   // turning circle at walking pace: pivots about the rear axle, radius ~ wheelbase / tan(steer)
        Bench b;
        for (float t = 0; t < 6.0f; t += kDt) { b.Step(b.Cruise(3.0f, 1.0f)); }
        const float w = std::abs(b.world->GetAngularVelocity(b.body));
        std::printf("3 m/s full lock: turning radius %.1f m\n", w > 1e-3f ? b.Speed() / w : 0.0f);
    }
    std::printf("skidpad (steady state after 8 s):\n");
    for (float target : {8.0f, 12.0f, 16.0f, 20.0f, 25.0f, 30.0f, 40.0f}) {
        std::printf("  %4.0f km/h:", target * 3.6f);
        for (float steer : {0.25f, 0.5f, 1.0f}) {
            Bench b;
            float acc = 0, v = 0, slip = 0;
            int n = 0;
            for (float t = 0; t < 14.0f; t += kDt) {
                b.Step(b.Cruise(target, t < 6.0f ? 0.0f : steer));
                if (t > 10.0f) {
                    v += b.Speed();
                    acc += b.Speed() * std::abs(b.world->GetAngularVelocity(b.body));
                    slip = std::max(slip, b.car.slip);
                    ++n;
                }
            }
            std::printf("  steer %.2f -> v %4.1f m/s, %4.2f g, slip %.2f |", steer, v / n, acc / n / 9.81f, slip);
        }
        std::printf("\n");
    }
    return 0;
}
