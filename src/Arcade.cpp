// Arcade mode systems. See Arcade.hpp for the overview.
#include "Arcade.hpp"
#include <algorithm>
#include <cmath>
#include "GameEvents.hpp"
#include "macro/core/Components.hpp"
#include "macro/core/input/IInput.hpp"
#include "macro/physics/PhysicsComponents.hpp"
#include "macro/physics/PhysicsModule.hpp"

namespace turbo {

using namespace macro;

namespace {

// Tuning (seconds, metres, health points).
constexpr float kRollTime = 0.9f;        ///< crate roulette
constexpr float kCrateRespawn = 4.0f;
constexpr float kRocketDamage = 50.0f, kSeekerDamage = 45.0f, kOilDamage = 20.0f;
constexpr float kWallDamageSpeed = 22.0f; ///< wall impacts faster than this hurt
constexpr float kWreckTime = 1.6f, kRespawnShield = 2.5f;
constexpr float kBoostTime = 1.6f, kShieldTime = 5.0f;
constexpr int kCrateRows = 3, kCratesPerRow = 4;

const Track& TrackOf(EngineContext& ctx) { return StateFor(ctx).track; }

/// Item from a crate. Cars further back get better items (rubber-banding, as in every kart racer).
ItemKind RollItem(Random& rng, int place, int carCount) {
    const float behind = carCount > 1 ? static_cast<float>(place - 1) / static_cast<float>(carCount - 1) : 0.0f;
    const float weights[] = {
        0.0f,                                    // None
        1.0f + 2.0f * behind,                    // Nitro
        2.0f - behind,                           // Oil
        2.0f,                                    // Rocket
        place > 1 ? 0.3f + 2.0f * behind : 0.0f, // Seeker (needs someone ahead)
        0.5f + behind,                           // Shield
    };
    float total = 0.0f;
    for (float w : weights) { total += w; }
    float pick = rng.NextFloat() * total;
    for (int i = 1; i < static_cast<int>(ItemKind::Count); ++i) {
        pick -= weights[i];
        if (pick <= 0.0f) { return static_cast<ItemKind>(i); }
    }
    return ItemKind::Nitro;
}

Entity SpawnCrate(World& world, IPhysicsWorld& physics, Vec2 position) {
    const Entity e = world.Create();
    world.Add<Name>(e, Name::From("ItemCrate"));
    world.Add<Transform>(e, Transform{Transform2D{position, 0.0f}});
    world.Add<ItemCrate>(e);
    BodyDesc bd;
    bd.type = BodyType::Static;
    bd.position = position;
    bd.entity = e;
    const BodyId body = physics.CreateBody(bd);
    ShapeDesc sd;
    sd.kind = ShapeKind::Box;
    sd.halfExtents = {0.8f, 0.8f};
    sd.isSensor = true;
    sd.filter.category = kPickupCategory;
    sd.filter.mask = kCarCategory;
    physics.AddShape(body, sd);
    world.Add<RigidBody>(e, RigidBody{body, BodyType::Static});
    return e;
}

void ResetOnTrack(IPhysicsWorld& physics, const Track& track, BodyId body, const Car& car) {
    const TrackSample& s = track.At(car.trackIndex);
    physics.SetTransform(body, s.center, s.tangent.Angle());
    physics.SetLinearVelocity(body, {});
    physics.SetAngularVelocity(body, 0.0f);
}

/// The car one place ahead (the seeker's target), or an invalid entity.
Entity CarAhead(World& world, const Car& car) {
    Entity found{};
    world.Each<Car>([&](Entity e, Car& other) {
        if (other.place + 1 == car.place) { found = e; }
    });
    return found;
}

void FireProjectile(EngineContext& ctx, World& world, IPhysicsWorld& physics, Entity owner, const Car& car, ItemKind kind) {
    const RigidBody* rb = world.Get<RigidBody>(owner);
    if (!rb) { return; }
    const Transform2D pose = physics.GetTransform(rb->body);
    const Vec2 forward = pose.Forward();
    const Vec2 start = pose.position + forward * 3.4f;
    const Entity e = world.Create();
    Projectile p;
    p.kind = kind;
    p.owner = owner;
    p.target = kind == ItemKind::Seeker ? CarAhead(world, car) : Entity{};
    p.speed = kind == ItemKind::Seeker ? 70.0f : 95.0f;
    p.life = kind == ItemKind::Seeker ? 12.0f : 6.0f;
    p.trackIndex = car.trackIndex;
    world.Add<Name>(e, Name::From(kind == ItemKind::Seeker ? "Seeker" : "Rocket"));
    world.Add<Transform>(e, Transform{Transform2D{start, pose.rotation}});
    BodyDesc bd;
    bd.type = BodyType::Dynamic;
    bd.position = start;
    bd.angle = pose.rotation;
    bd.linearVelocity = forward * (p.speed + std::max(0.0f, car.speed));
    bd.bullet = true;
    bd.fixedRotation = true;
    bd.entity = e;
    const BodyId body = physics.CreateBody(bd);
    ShapeDesc sd;
    sd.kind = ShapeKind::Circle;
    sd.radius = 0.45f;
    sd.density = 2.0f;
    sd.friction = 0.0f;
    sd.restitution = 1.0f; // rockets bounce off walls
    sd.filter.category = kProjectileCategory;
    // Seekers fly through walls (they follow the track); rockets bounce.
    sd.filter.mask = kind == ItemKind::Seeker ? kCarCategory : (kCarCategory | kWallCategory);
    physics.AddShape(body, sd);
    world.Add<RigidBody>(e, RigidBody{body, BodyType::Dynamic});
    world.Add<Projectile>(e, p);
    (void)ctx;
}

void DropOil(World& world, IPhysicsWorld& physics, Entity owner) {
    const RigidBody* rb = world.Get<RigidBody>(owner);
    if (!rb) { return; }
    const Transform2D pose = physics.GetTransform(rb->body);
    const Vec2 position = pose.position - pose.Forward() * 3.6f;
    const Entity e = world.Create();
    world.Add<Name>(e, Name::From("OilSlick"));
    world.Add<Transform>(e, Transform{Transform2D{position, pose.rotation}});
    world.Add<OilSlick>(e, OilSlick{owner});
    BodyDesc bd;
    bd.type = BodyType::Static;
    bd.position = position;
    bd.entity = e;
    const BodyId body = physics.CreateBody(bd);
    ShapeDesc sd;
    sd.kind = ShapeKind::Circle;
    sd.radius = 1.7f;
    sd.isSensor = true;
    sd.filter.category = kPickupCategory;
    sd.filter.mask = kCarCategory;
    physics.AddShape(body, sd);
    world.Add<RigidBody>(e, RigidBody{body, BodyType::Static});
}

void UseItem(EngineContext& ctx, World& world, IPhysicsWorld& physics, Entity e, Car& car, ArcadeCar& a) {
    const ItemKind item = a.item;
    if (item == ItemKind::None || a.rollTimer > 0.0f || a.wreckTimer > 0.0f) { return; }
    a.item = ItemKind::None;
    a.holdTimer = 0.0f;
    switch (item) {
        case ItemKind::Nitro: a.boostTimer = kBoostTime; break;
        case ItemKind::Shield: a.shieldTimer = kShieldTime; break;
        case ItemKind::Oil: DropOil(world, physics, e); break;
        case ItemKind::Rocket:
        case ItemKind::Seeker: FireProjectile(ctx, world, physics, e, car, item); break;
        default: break;
    }
    const RigidBody* rb = world.Get<RigidBody>(e);
    ++StateFor(ctx).arcadeStats[1];
    ctx.events->Enqueue(ItemUsedEvent{e, item, rb ? physics.GetTransform(rb->body).position : Vec2{}});
}

/// Damage a car. Shields and the post-respawn grace period block it; at 0 health the car is wrecked.
void Damage(EngineContext& ctx, World& world, Entity victim, Entity by, float amount, Vec2 point, bool spin) {
    ArcadeCar* a = world.Get<ArcadeCar>(victim);
    if (!a || a->wreckTimer > 0.0f || a->out) { return; }
    if (a->shieldTimer > 0.0f || a->invulnTimer > 0.0f) {
        ctx.events->Enqueue(CarHitEvent{victim, by, point, 0.0f, true});
        return;
    }
    a->health -= amount;
    a->flashTimer = 0.3f;
    ArcadeCar* attacker = by != victim ? world.Get<ArcadeCar>(by) : nullptr;
    if (attacker) { ++attacker->hitsDealt; attacker->score += 100; }
    if (spin) {
        a->spinTimer = 0.9f;
        if (IPhysicsWorld* physics = ctx.services->Get<IPhysicsWorld>()) {
            if (const RigidBody* rb = world.Get<RigidBody>(victim)) {
                const Car* car = world.Get<Car>(victim);
                physics->SetAngularVelocity(rb->body, (car && car->index % 2 ? 1.0f : -1.0f) * 9.0f);
                physics->SetLinearVelocity(rb->body, physics->GetLinearVelocity(rb->body) * 0.45f);
            }
        }
    }
    ++StateFor(ctx).arcadeStats[2];
    ctx.events->Enqueue(CarHitEvent{victim, by, point, amount, false});
    if (a->health <= 0.0f) {
        a->health = 0.0f;
        a->lives = static_cast<std::int8_t>(std::max(0, a->lives - 1));
        a->wreckTimer = kWreckTime;
        a->item = ItemKind::None;
        a->rollTimer = a->boostTimer = a->spinTimer = 0.0f;
        if (attacker) { attacker->score += 400; }
        ++StateFor(ctx).arcadeStats[3];
        ctx.events->Enqueue(CarWreckedEvent{victim, point, a->lives == 0});
    }
}

/// AI item use: simple rules that read the race situation.
bool AiWantsToUse(World& world, IPhysicsWorld& physics, Entity self, const Car& car, const CarControls& controls, const ArcadeCar& a) {
    switch (a.item) {
        case ItemKind::Nitro: return a.holdTimer > 0.6f && std::abs(controls.steer) < 0.15f && controls.throttle > 0.8f;
        case ItemKind::Shield: return a.holdTimer > 1.0f;
        case ItemKind::Seeker: return a.holdTimer > 0.8f && car.place > 1;
        case ItemKind::Oil:
        case ItemKind::Rocket: {
            const RigidBody* rb = world.Get<RigidBody>(self);
            if (!rb) { return false; }
            const Transform2D pose = physics.GetTransform(rb->body);
            bool target = false;
            world.Each<Car, RigidBody>([&](Entity e, Car&, RigidBody& other) {
                if (e == self || target) { return; }
                const Vec2 d = physics.GetTransform(other.body).position - pose.position;
                const float along = d.Dot(pose.Forward()), across = std::abs(d.Dot(pose.Forward().Perp()));
                if (a.item == ItemKind::Rocket) { target = along > 4.0f && along < 45.0f && across < along * 0.12f + 1.0f; }
                else { target = along < -3.0f && along > -18.0f && across < 3.0f; }
            });
            return target || a.holdTimer > (a.item == ItemKind::Rocket ? 8.0f : 4.0f);
        }
        default: return false;
    }
}

bool IsArcade(World& world) {
    const RaceState* race = world.GetResource<RaceState>();
    return race && race->mode == GameMode::Arcade;
}

/// Before the car dynamics: item roulette, item use, and control overrides (wrecked / spinning cars).
void ArcadeBeforeDynamics(EngineContext& ctx, World& world, float dt) {
    IPhysicsWorld* physics = ctx.services->Get<IPhysicsWorld>();
    RaceState* race = world.GetResource<RaceState>();
    if (!physics || !race || race->mode != GameMode::Arcade || race->phase == RacePhase::Countdown) { return; }
    std::vector<Entity> users;
    world.Each<Car, ArcadeCar, CarControls>([&](Entity e, Car& car, ArcadeCar& a, CarControls& controls) {
        if (a.rollTimer > 0.0f) { a.rollTimer = std::max(0.0f, a.rollTimer - dt); }
        if (a.item != ItemKind::None && a.rollTimer <= 0.0f) { a.holdTimer += dt; }
        const bool human = car.driver == DriverKind::Player && !race->autopilot;
        const bool use = human ? a.useQueued : (car.driver != DriverKind::External && AiWantsToUse(world, *physics, e, car, controls, a));
        a.useQueued = false;
        if (use) { users.push_back(e); }
        if (a.wreckTimer > 0.0f || a.out) { controls = CarControls{.brake = 1.0f, .handbrake = true}; }
        else if (a.spinTimer > 0.0f) { controls = CarControls{}; }
    });
    for (Entity e : users) { // after the iteration: using an item creates entities
        if (Car* car = world.Get<Car>(e); car) { UseItem(ctx, world, *physics, e, *car, *world.Get<ArcadeCar>(e)); }
    }
}

/// After the car dynamics: nitro thrust, timers, wreck -> respawn / out, crate respawns, projectile guidance.
void ArcadeAfterDynamics(EngineContext& ctx, World& world, float dt) {
    IPhysicsWorld* physics = ctx.services->Get<IPhysicsWorld>();
    RaceState* race = world.GetResource<RaceState>();
    if (!physics || !race || race->mode != GameMode::Arcade) { return; }
    const Track& track = TrackOf(ctx);
    std::vector<Entity> eliminated;
    world.Each<Car, ArcadeCar, CarSpec, RigidBody>([&](Entity e, Car& car, ArcadeCar& a, CarSpec& spec, RigidBody& rb) {
        if (a.boostTimer > 0.0f) {
            a.boostTimer -= dt;
            const Transform2D pose = physics->GetTransform(rb.body);
            physics->ApplyForceToCenter(rb.body, pose.Forward() * (spec.engineForce * 1.4f));
        }
        a.shieldTimer = std::max(0.0f, a.shieldTimer - dt);
        a.invulnTimer = std::max(0.0f, a.invulnTimer - dt);
        a.spinTimer = std::max(0.0f, a.spinTimer - dt);
        a.flashTimer = std::max(0.0f, a.flashTimer - dt);
        if (a.wreckTimer > 0.0f) {
            physics->SetLinearVelocity(rb.body, physics->GetLinearVelocity(rb.body) * 0.9f);
            a.wreckTimer -= dt;
            if (a.wreckTimer <= 0.0f) {
                a.wreckTimer = 0.0f;
                if (a.lives <= 0) {
                    a.out = true;
                    if (car.driver == DriverKind::Player) { race->gameOver = true; }
                    else { eliminated.push_back(e); }
                } else {
                    ResetOnTrack(*physics, track, rb.body, car);
                    a.health = 100.0f;
                    a.invulnTimer = kRespawnShield;
                }
            }
        }
    });
    // Knocked-out opponents leave the race: destroyed at the end of the frame (their bodies are released
    // by the physics module), and the field shrinks so positions and the finish still add up.
    for (Entity e : eliminated) {
        world.DestroyDeferred(e);
        if (race->carCount > 1) { --race->carCount; }
        ++StateFor(ctx).arcadeStats[4];
        ctx.log->Info("TurboRacers", "A car was knocked out ({} left)", race->carCount);
    }

    std::vector<Vec2> respawns; // spawning creates entities: collect first, spawn after the iteration
    world.Each<CrateRespawn>([&](Entity e, CrateRespawn& r) {
        r.timer -= dt;
        if (r.timer <= 0.0f && r.timer + dt > 0.0f) { respawns.push_back(r.position); world.DestroyDeferred(e); }
    });
    for (Vec2 p : respawns) { SpawnCrate(world, *physics, p); }
    world.Each<ItemCrate>([&](Entity, ItemCrate& c) { c.spin += dt * 1.5f; });

    world.Each<OilSlick>([&](Entity e, OilSlick& o) {
        o.armTimer = std::max(0.0f, o.armTimer - dt);
        o.life -= dt;
        if (o.life <= 0.0f) { world.DestroyDeferred(e); }
    });

    // Projectiles keep a constant speed: rockets along their (bounced) direction, seekers steer.
    const float sampleSpacing = track.Length() / static_cast<float>(std::max<std::size_t>(1, track.Samples().size()));
    world.Each<Projectile, RigidBody>([&](Entity e, Projectile& p, RigidBody& rb) {
        p.life -= dt;
        if (p.life <= 0.0f) { world.DestroyDeferred(e); return; }
        const Transform2D pose = physics->GetTransform(rb.body);
        Vec2 v = physics->GetLinearVelocity(rb.body);
        Vec2 dir = v.LengthSq() > 1e-4f ? v.Normalized() : Vec2::FromAngle(pose.rotation);
        if (p.kind == ItemKind::Seeker) {
            const TrackProjection proj = track.Project(pose.position, p.trackIndex);
            p.trackIndex = proj.index;
            Vec2 aim = track.At(static_cast<std::uint32_t>((proj.index + static_cast<std::uint32_t>(14.0f / std::max(sampleSpacing, 0.1f))) %
                                                           track.Samples().size())).center;
            if (const RigidBody* target = world.IsAlive(p.target) ? world.Get<RigidBody>(p.target) : nullptr) {
                const Vec2 t = physics->GetTransform(target->body).position;
                if ((t - pose.position).Length() < 30.0f) { aim = t; }
            }
            const Vec2 want = (aim - pose.position).Normalized();
            dir = (dir + (want - dir) * std::min(1.0f, dt * 6.0f)).Normalized();
        }
        physics->SetLinearVelocity(rb.body, dir * p.speed);
        physics->SetTransform(rb.body, pose.position, dir.Angle());
    });
    const auto& stats = StateFor(ctx).arcadeStats;
    auto channel = ctx.channels->Define("arcade.stats", stats.size());
    std::copy(stats.begin(), stats.end(), channel.begin());
}

} // namespace

const char* ItemName(ItemKind item) {
    switch (item) {
        case ItemKind::Nitro: return "NITRO";
        case ItemKind::Oil: return "OIL SLICK";
        case ItemKind::Rocket: return "ROCKET";
        case ItemKind::Seeker: return "SEEKER";
        case ItemKind::Shield: return "SHIELD";
        default: return "";
    }
}

CarSpec ArcadeSpec() {
    CarSpec s;
    s.engineForce = 13500.0f;
    s.brakeForce = 21000.0f;
    s.grip = 2.1f;
    s.corneringFront = 11.0f;
    s.corneringRear = 13.5f; // more rear grip than front: stable, hard to spin
    s.maxSteer = 0.6f;
    s.topSpeed = 72.0f;
    s.gearChangeDelay = 0.05f;
    s.reverseSpeed = 14.0f;
    return s;
}

SurfaceInfo ArcadeSurface(SurfaceInfo sim) {
    if (sim.gripScale >= 1.0f) { return sim; }
    return SurfaceInfo{0.8f, 3.0f};
}

void SetupArcadeRace(EngineContext& ctx, GameState& state, World& world) {
    IPhysicsWorld* physics = ctx.services->Get<IPhysicsWorld>();
    const Track& track = state.track;
    const auto& samples = track.Samples();
    if (physics && !samples.empty()) {
        const float half = track.Params().roadHalfWidth;
        for (int row = 0; row < kCrateRows; ++row) {
            const float fraction = (static_cast<float>(row) + 0.55f) / static_cast<float>(kCrateRows);
            const TrackSample& s = samples[static_cast<std::size_t>(fraction * static_cast<float>(samples.size())) % samples.size()];
            for (int k = 0; k < kCratesPerRow; ++k) {
                const float lateral = half * (-0.7f + 1.4f * static_cast<float>(k) / static_cast<float>(kCratesPerRow - 1));
                SpawnCrate(world, *physics, s.center + s.normal * lateral);
            }
        }
    }
    std::vector<Entity> cars; // collect first: adding components while iterating may move the pools
    world.Each<Car>([&](Entity e, Car&) { cars.push_back(e); });
    for (Entity e : cars) { world.Add<ArcadeCar>(e); }
    state.arcadeStats = {};
}

void RegisterArcadeSystems(EngineContext& ctx) {
    EngineContext c = ctx;
    // Input is per frame, the race runs in fixed steps: remember the press until the next step reads it.
    ctx.scheduler->Add("Turbo.ArcadeInput", Phase::Update, [c](World& world, const FrameTime&) mutable {
        IInput* input = c.services->Get<IInput>();
        const RaceState* race = world.GetResource<RaceState>();
        if (!input || !race || race->mode != GameMode::Arcade || race->paused || !race->player.IsValid()) { return; }
        if (input->Action("UseItem").pressed) {
            if (ArcadeCar* a = world.Get<ArcadeCar>(race->player)) { a->useQueued = true; }
        }
    }, ctx.owner, -900);
    ctx.scheduler->Add("Turbo.ArcadeItems", Phase::FixedUpdate, [c](World& world, const FrameTime& t) mutable {
        ArcadeBeforeDynamics(c, world, t.fixedDeltaTime);
    }, ctx.owner, 15); // after Turbo.Controls (10), before Turbo.CarDynamics (20)
    ctx.scheduler->Add("Turbo.ArcadeEffects", Phase::FixedUpdate, [c](World& world, const FrameTime& t) mutable {
        ArcadeAfterDynamics(c, world, t.fixedDeltaTime);
    }, ctx.owner, 25);

    // Crates and oil: sensor overlaps.
    ctx.events->Subscribe<TriggerEnterEvent>([c](const TriggerEnterEvent& e) mutable {
        World& world = *c.world;
        if (!IsArcade(world) || !world.IsAlive(e.trigger)) { return; }
        ArcadeCar* a = world.Get<ArcadeCar>(e.other);
        const Car* car = world.Get<Car>(e.other);
        if (!a || !car) { return; }
        const Transform* t = world.Get<Transform>(e.trigger);
        const Vec2 point = t ? t->local.position : Vec2{};
        if (world.Has<ItemCrate>(e.trigger)) {
            world.DestroyDeferred(e.trigger); // the crate is gone this frame; a marker brings it back
            const Entity marker = world.Create();
            world.Add<CrateRespawn>(marker, CrateRespawn{point, kCrateRespawn});
            if (a->item == ItemKind::None && a->rollTimer <= 0.0f && a->wreckTimer <= 0.0f) {
                const RaceState* race = world.GetResource<RaceState>();
                a->item = RollItem(*c.random, car->place, race ? race->carCount : 1);
                a->rollTimer = kRollTime;
                a->holdTimer = 0.0f;
                ++StateFor(c).arcadeStats[0];
                a->score += 10;
                c.events->Enqueue(ItemPickedEvent{e.other, point});
            }
        } else if (const OilSlick* oil = world.Get<OilSlick>(e.trigger)) {
            if (e.other == oil->owner && oil->armTimer > 0.0f) { return; } // dropping it is not driving into it
            world.DestroyDeferred(e.trigger);
            Damage(c, world, e.other, oil->owner, kOilDamage, point, true);
        }
    }, ctx.owner);

    // Rockets and seekers: contacts with cars (damage) and walls (bounce, at most three times).
    ctx.events->Subscribe<CollisionEnterEvent>([c](const CollisionEnterEvent& e) mutable {
        World& world = *c.world;
        if (!IsArcade(world)) { return; }
        for (auto [self, other] : {std::pair{e.contact.a, e.contact.b}, std::pair{e.contact.b, e.contact.a}}) {
            Projectile* p = world.IsAlive(self) ? world.Get<Projectile>(self) : nullptr;
            if (!p) { continue; }
            if (world.Has<Car>(other)) {
                Damage(c, world, other, p->owner, p->kind == ItemKind::Seeker ? kSeekerDamage : kRocketDamage, e.contact.point, true);
                world.DestroyDeferred(self);
            } else if (world.Has<TrackBody>(other) && ++p->bounces > 3) {
                world.DestroyDeferred(self);
            }
        }
        // Hard wall hits cost a little health too.
        if (e.contact.approachSpeed > kWallDamageSpeed) {
            const bool wall = world.Has<TrackBody>(e.contact.a) || world.Has<TrackBody>(e.contact.b);
            for (Entity car : {e.contact.a, e.contact.b}) {
                if (wall && world.Has<ArcadeCar>(car)) {
                    Damage(c, world, car, car, (e.contact.approachSpeed - kWallDamageSpeed) * 1.5f, e.contact.point, false);
                }
            }
        }
    }, ctx.owner);
}

} // namespace turbo
