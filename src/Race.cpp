// Race setup and the gameplay systems: controls, car dynamics, track progress, laps, positions.
#include "Race.hpp"
#include "Menu.hpp"
#include <algorithm>
#include <cmath>
#include <optional>
#include "AiDriver.hpp"
#include "Arcade.hpp"
#include "CarPhysics.hpp"
#include "GameEvents.hpp"
#include "NeuralDriver.hpp"
#include "RlBridge.hpp"
#include "macro/audio/AudioComponents.hpp"
#include "macro/core/Components.hpp"
#include "macro/core/input/IInput.hpp"
#include "macro/physics/PhysicsComponents.hpp"
#include "macro/physics/PhysicsModule.hpp"
#include "macro/core/render/RenderComponents.hpp"

namespace turbo {

using namespace macro;
using namespace macro::literals;

namespace {
constexpr Color kCarColors[] = {
    Color::FromHex(0xE8443AFF), Color::FromHex(0x3A8EE8FF), Color::FromHex(0xF2C14EFF),
    Color::FromHex(0x5DD39EFF), Color::FromHex(0xB366E8FF), Color::FromHex(0xF28F3BFF),
    Color::FromHex(0xEEEEEEFF), Color::FromHex(0x4A4A4AFF),
};
} // namespace

namespace {
/// Float from an external channel (URL, Python) -> int in [lo, hi]. Clamps *before* converting:
/// casting a huge or NaN float to int is undefined behaviour.
int ToIntClamped(float v, int lo, int hi) {
    if (!std::isfinite(v)) { return lo; }
    return static_cast<int>(std::clamp(v, static_cast<float>(lo), static_cast<float>(hi)));
}
} // namespace

RaceConfig ReadRaceConfig(EngineContext& ctx) {
    RaceConfig cfg;
    const auto c = ctx.channels->Get("game.config");
    if (c.size() >= 1 && c[0] > 0) { cfg.carCount = ToIntClamped(c[0], 1, 8); }
    if (c.size() >= 2 && c[1] > 0) { cfg.laps = ToIntClamped(c[1], 1, 999); }
    if (c.size() >= 3) { cfg.externalCars = ToIntClamped(c[2], 0, cfg.carCount); }
    if (c.size() >= 4) { cfg.hasPlayer = c[3] > 0.5f; }
    if (c.size() >= 5 && c[4] >= 0.0f) { cfg.neuralCars = ToIntClamped(c[4], 0, cfg.carCount); }
    if (c.size() >= 6) { cfg.firstExternalSlot = ToIntClamped(c[5], 0, std::max(0, cfg.carCount - cfg.externalCars)); }
    if (c.size() >= 7 && c[6] >= 0.0f) { cfg.mode = ToIntClamped(c[6], 0, 1); }
    if (!ctx.services->Has<IInput>()) { cfg.hasPlayer = false; } // headless: nobody at the keyboard
    return cfg;
}

void DefinePlayerActions(EngineContext& ctx) {
    IInput* input = ctx.services->Get<IInput>();
    if (!input) { return; }
    using B = InputBinding;
    ActionDesc throttle{"Throttle", ActionType::Axis,
        {B::FromKey(Key::W), B::FromKey(Key::Up), B::FromGamepadAxis(GamepadAxis::RightTrigger, 1.0f, 0.05f)},
        0.0f, 1.0f, 4.0f, 6.0f};
    ActionDesc brake{"Brake", ActionType::Axis,
        {B::FromKey(Key::S), B::FromKey(Key::Down), B::FromGamepadAxis(GamepadAxis::LeftTrigger, 1.0f, 0.05f)},
        0.0f, 1.0f, 5.0f, 8.0f};
    ActionDesc steer{"Steer", ActionType::Axis,
        {B::FromKeyAxis(Key::A, Key::D), B::FromKeyAxis(Key::Left, Key::Right), B::FromGamepadAxis(GamepadAxis::LeftX, 1.0f, 0.12f)},
        -1.0f, 1.0f, 3.5f, 5.0f};
    ActionDesc handbrake{"Handbrake", ActionType::Button, {B::FromKey(Key::Space), B::FromGamepadButton(GamepadButton::South)}, 0.0f, 1.0f};
    ActionDesc reset{"ResetCar", ActionType::Button, {B::FromKey(Key::R), B::FromGamepadButton(GamepadButton::North)}, 0.0f, 1.0f};
    ActionDesc restart{"Restart", ActionType::Button, {B::FromKey(Key::F5), B::FromGamepadButton(GamepadButton::Back)}, 0.0f, 1.0f};
    ActionDesc guide{"ToggleGuide", ActionType::Button, {B::FromKey(Key::G), B::FromGamepadButton(GamepadButton::West)}, 0.0f, 1.0f};
    ActionDesc autopilot{"Autopilot", ActionType::Button, {B::FromKey(Key::F2), B::FromGamepadButton(GamepadButton::RightStick)}, 0.0f, 1.0f};
    ActionDesc pause{"Pause", ActionType::Button, {B::FromKey(Key::P), B::FromGamepadButton(GamepadButton::Start)}, 0.0f, 1.0f};
    ActionDesc gizmos{"Gizmos", ActionType::Button, {B::FromKey(Key::F3), B::FromGamepadButton(GamepadButton::LeftStick)}, 0.0f, 1.0f};
    ActionDesc useItem{"UseItem", ActionType::Button,
        {B::FromKey(Key::E), B::FromKey(Key::LeftShift), B::FromMouse(MouseButton::Right), B::FromGamepadButton(GamepadButton::RightShoulder),
         B::FromGamepadButton(GamepadButton::LeftShoulder)}, 0.0f, 1.0f};
    ActionDesc mouseDrive{"MouseDrive", ActionType::Button, {B::FromMouse(MouseButton::Middle)}, 0.0f, 1.0f};
#if defined(__APPLE__)
    ActionDesc fullscreen{"Fullscreen", ActionType::Button, {}, 0.0f, 1.0f}; // F11 is macOS's "show desktop": Ctrl+Cmd+F instead (Presentation)
#else
    ActionDesc fullscreen{"Fullscreen", ActionType::Button, {B::FromKey(Key::F11)}, 0.0f, 1.0f};
#endif
    for (const ActionDesc& a : {throttle, brake, steer, handbrake, reset, restart, guide, pause, autopilot, gizmos, mouseDrive, fullscreen, useItem}) {
        input->DefineAction(a);
    }
    DefineMenuActions(*input);
}

void BuildRace(EngineContext& ctx, GameState& state, std::uint64_t seed) {
    World& world = *ctx.world;
    IPhysicsWorld* physics = ctx.services->Get<IPhysicsWorld>();
    const RaceConfig cfg = ReadRaceConfig(ctx);

    state.trackSeed = seed;
    state.track.Generate(seed);
    state.trackField.seed = 0; // the track's distance field is rebuilt lazily by the presentation

    RaceState race;
    race.trackSeed = seed;
    race.totalLaps = cfg.laps;
    race.carCount = static_cast<std::uint8_t>(cfg.carCount);
    race.countdown = ctx.services->Has<IInput>() ? 3.0f : 0.0f; // no countdown for headless training
    race.mode = cfg.mode >= 0 ? static_cast<GameMode>(cfg.mode) : state.nextMode;

    // Static walls (infield + outer) as Box2D chains.
    if (physics) {
        const Entity walls = world.Create();
        world.Add<TrackBody>(walls);
        world.Add<Name>(walls, Name::From("TrackWalls"));
        BodyDesc bd;
        bd.type = BodyType::Static;
        bd.entity = walls;
        const BodyId body = physics->CreateBody(bd);
        CollisionFilter filter;
        filter.category = kWallCategory;
        for (bool left : {true, false}) {
            const auto loop = state.track.WallLoop(left);
            physics->AddChain(body, loop, true, 0.4f, filter);
        }
        world.Add<RigidBody>(walls, RigidBody{body, BodyType::Static});
    }

    // Cars on the grid. Slot order: externals first (RL agents get the pole), then player, then AI; the last
    // `neuralCars` AI slots are driven by the trained network when the model asset is available.
    Random rng(seed, 0xca75);
    const NeuralNetworkHandle model{state.neuralModel};
    const NeuralNetwork* net = ctx.assets->Get(model);
    const bool neuralAvailable = net && !net->isFallback;
    const int firstNeural = neuralAvailable ? cfg.carCount - cfg.neuralCars : cfg.carCount;
    const int extBegin = cfg.firstExternalSlot, extEnd = cfg.firstExternalSlot + cfg.externalCars;
    bool playerPlaced = false;
    for (int i = 0; i < cfg.carCount; ++i) {
        const Entity e = world.Create();
        const Transform2D pose = state.track.GridSlot(i);
        const CarSpec spec = race.mode == GameMode::Arcade ? ArcadeSpec() : CarSpec{};
        Car car;
        car.index = static_cast<std::uint8_t>(i);
        car.color = kCarColors[i % std::size(kCarColors)];
        car.lap = -1; // grid is behind the line: crossing it starts lap 1
        car.place = static_cast<std::uint8_t>(i + 1);
        const TrackProjection proj = state.track.Project(pose.position, 0, true);
        car.trackIndex = proj.index;
        car.distanceOnLap = proj.distance;
        car.raceDistance = proj.distance - state.track.Length();

        if (i >= extBegin && i < extEnd) {
            car.driver = DriverKind::External;
            RlAgent agent;
            agent.index = static_cast<std::uint8_t>(i - extBegin);
            agent.previousRaceDistance = car.raceDistance;
            world.Add<RlAgent>(e, agent);
            // The steering-behaviour driver acts as an *expert* for external agents (imitation learning
            // targets in car{i}.expert); it does not control the car.
            AiDriver expert;
            expert.skill = 0.95f;
            expert.aggression = 0.5f;
            world.Add<AiDriver>(e, expert);
        } else if (cfg.hasPlayer && !playerPlaced) {
            car.driver = DriverKind::Player;
            race.player = e;
            playerPlaced = true;
        } else {
            car.driver = DriverKind::AI;
            AiDriver ai;
            ai.skill = rng.Range(0.86f, 0.97f);
            ai.lineOffset = rng.Range(-1.2f, 1.2f);
            ai.wanderPhase = rng.NextFloat();
            ai.aggression = rng.NextFloat();
            world.Add<AiDriver>(e, ai); // also the fallback / cool-down driver for neural cars
            if (i >= firstNeural && !(i >= extBegin && i < extEnd)) {
                car.driver = DriverKind::Neural;
                world.Add<NeuralDriver>(e, NeuralDriver{model});
            }
        }

        world.Add<Name>(e, Name::From(car.driver == DriverKind::Player ? "Player" : car.driver == DriverKind::Neural ? "NeuralCar" : "Car"));
        world.Add<Transform>(e, Transform{pose});
        world.Add<CarSpec>(e, spec);
        world.Add<CarControls>(e);
        if (physics) { world.Add<RigidBody>(e, RigidBody{CreateCarBody(*physics, spec, pose, e), BodyType::Dynamic}); }
        Sprite sprite;
        sprite.texture = state.carTexture;
        sprite.size = {spec.length, spec.width};
        sprite.tint = car.color;
        sprite.layer = 10;
        world.Add<Sprite>(e, sprite);
        if (car.driver == DriverKind::Player) {
            CameraComponent cam;
            cam.camera.referenceExtent = {80.0f, 45.0f};
            world.Add<CameraComponent>(e, cam);
            world.Add<AudioListener>(e);
        }
        world.Add<Car>(e, car);
    }
    if (!race.player.IsValid()) {
        // Spectator camera on the first car when nobody is playing.
        world.Each<Car>([&](Entity e, Car& c) {
            if (c.index == 0) {
                CameraComponent cam;
                cam.camera.referenceExtent = {80.0f, 45.0f};
                world.Add<CameraComponent>(e, cam);
                world.Add<AudioListener>(e);
            }
        });
    }
    world.SetResource<RaceState>(race);
    if (race.mode == GameMode::Arcade) { SetupArcadeRace(ctx, state, world); }
    const TrackStats& ts = state.track.Stats();
    ctx.log->Info("TurboRacers", "Race built: seed {} | track {:.0f} m, tightest corner {:.0f} m, clearance {:.0f} m ({} attempt(s)) | {} cars | {} laps | {}",
                  seed, state.track.Length(), ts.minCornerRadius, ts.minClearance, ts.attempts, cfg.carCount, cfg.laps,
                  race.mode == GameMode::Arcade ? "arcade" : "sim");
}

namespace {

void ResetCarOnTrack(IPhysicsWorld& physics, const Track& track, const RigidBody& rb, Car& car) {
    const TrackSample& s = track.At(car.trackIndex);
    physics.SetTransform(rb.body, s.center, s.tangent.Angle());
    physics.SetLinearVelocity(rb.body, {});
    physics.SetAngularVelocity(rb.body, 0.0f);
}

namespace {

/// Mouse drive: the car tries to face the pointer. Distance from the car sets the throttle; a pointer
/// in the 90 degree cone behind the car (outside the 270 degree front cone) means reverse towards it.
CarControls MouseDriveControls(const IInput& input, World& world, RaceState& race, const Transform2D& pose, const Car& car) {
    CarControls c;
    // The camera as the renderer sees it: its centre is the camera entity's position.
    std::optional<Camera2D> camera;
    world.Each<CameraComponent, WorldTransform>([&](Entity, CameraComponent& cam, WorldTransform& wt) {
        if (cam.active && !camera) { camera = cam.camera; camera->center = wt.value.position; }
    });
    const Vec2 window = input.WindowSize();
    if (!camera || window.x < 1.0f || window.y < 1.0f) { return c; }
    const Vec2 target = camera->ScreenToWorld(input.MousePosition(), window); // only the ratio matters
    race.mouseTarget = target;
    const Vec2 toTarget = target - pose.position;
    const float distance = toTarget.Length();
    const float angle = WrapAngle(toTarget.Angle() - pose.rotation); // + = pointer to the left
    constexpr float kFrontCone = kPi * 0.75f;                          // half of 270 degrees
    // Full pedal once the pointer is 40 % of the visible height away.
    const float fullAt = 0.4f * camera->VisibleExtent(window).y;
    const float pedal = std::clamp((distance - 2.0f) / std::max(fullAt, 1.0f), 0.0f, 1.0f);
    race.mouseReverse = std::abs(angle) > kFrontCone;
    if (!race.mouseReverse) {
        c.steer = std::clamp(-angle * 2.0f, -1.0f, 1.0f); // +steer = right
        c.throttle = pedal;
        // Pointer well off to the side at speed: lift, so the front tyres can turn the car.
        if (std::abs(angle) > 1.2f && std::abs(car.speed) > 12.0f) { c.throttle *= 0.3f; }
    } else {
        // Reversing: steering right swings the tail right. `rear` is the pointer's angle measured
        // from straight behind, + = towards the car's right.
        const float rear = WrapAngle(angle - kPi);
        c.steer = std::clamp(rear * 2.0f, -1.0f, 1.0f);
        c.brake = std::max(pedal, 0.3f); // held at a standstill this engages reverse
        if (car.speed > 3.0f) { c.brake = 1.0f; } // still rolling forward: stop first
    }
    return c;
}

} // namespace

void UpdateControls(EngineContext& ctx, GameState& state, World& world, const FrameTime& time) {
    RaceState* race = world.GetResource<RaceState>();
    IInput* input = ctx.services->Get<IInput>();
    IPhysicsWorld* physics = ctx.services->Get<IPhysicsWorld>();
    if (!race || !physics) { return; }
    const bool frozen = race->phase == RacePhase::Countdown;
    // Pass 1 (serial): player and external agents (input, channels); collect the autonomous drivers.
    std::vector<Entity>& autonomous = state.autonomousScratch;
    autonomous.clear();
    world.Each<Car, CarControls, RigidBody>([&](Entity e, Car& car, CarControls& controls, RigidBody& rb) {
        controls = {};
        // Finished cars do a cool-down lap on autopilot (never park on the racing line).
        const DriverKind kind = (car.finished && car.driver != DriverKind::External) ? DriverKind::AI : car.driver;
        if (kind == DriverKind::AI || kind == DriverKind::Neural) {
            autonomous.push_back(e);
            return;
        }
        switch (kind) {
            case DriverKind::Player:
                if (race->autopilot) { // demo / attract mode: the trained network drives (steering AI if no model)
                    const Transform2D pose = physics->GetTransform(rb.body);
                    const Vec2 velocity = physics->GetLinearVelocity(rb.body);
                    const NeuralNetwork* nn = ctx.assets->Get(NeuralNetworkHandle{state.neuralModel});
                    if (nn && !nn->isFallback) {
                        if (!world.Has<NeuralDriver>(e)) { world.Add<NeuralDriver>(e, NeuralDriver{.model = NeuralNetworkHandle{state.neuralModel}}); }
                        controls = ComputeNeuralControls(state, *physics, *nn, car, *world.Get<NeuralDriver>(e), pose, velocity,
                                                         time.fixedDeltaTime, &state.neuralTrace);
                        break;
                    }
                    state.neuralTrace.valid = false;
                    if (!world.Has<AiDriver>(e)) { world.Add<AiDriver>(e, AiDriver{.skill = 0.92f}); }
                    if (AiDriver* ai = world.Get<AiDriver>(e)) {
                        const AiContext actx{state.track, *physics, world, time.fixedDeltaTime};
                        controls = ComputeAiControls(actx, e, car, *ai, *world.Get<CarSpec>(e), pose, velocity);
                    }
                    break;
                }
                if (race->mouseDrive && input) {
                    controls = MouseDriveControls(*input, world, *race, physics->GetTransform(rb.body), car);
                    break;
                }
                if (input) {
                    controls.throttle = input->Action("Throttle").value;
                    controls.brake = input->Action("Brake").value;
                    controls.steer = input->Action("Steer").value;
                    controls.handbrake = input->Action("Handbrake").down;
                    if (input->Action("ResetCar").pressed) { ResetCarOnTrack(*physics, state.track, rb, car); }
                }
                break;
            case DriverKind::External: {
                const RlAgent* agent = world.Get<RlAgent>(e);
                controls = ReadExternalControls(ctx, agent ? agent->index : 0);
                break;
            }
            default: break;
        }
        if (frozen) { controls = CarControls{}; }
    });

    // Pass 2 (parallel): every AI / neural driver decides independently. Each reads the shared world
    // and physics (queries only - nothing is stepping now) and writes only its own components, so
    // the cars are spread over the job system's threads with no locking.
    ctx.jobs->ParallelFor(static_cast<std::uint32_t>(autonomous.size()), 1, [&](std::uint32_t begin, std::uint32_t end, std::uint32_t) {
        for (std::uint32_t i = begin; i < end; ++i) {
            const Entity e = autonomous[i];
            Car& car = *world.Get<Car>(e);
            CarControls& controls = *world.Get<CarControls>(e);
            const RigidBody& rb = *world.Get<RigidBody>(e);
            const DriverKind kind = car.finished ? DriverKind::AI : car.driver;
            switch (kind) {
            case DriverKind::Neural: {
                const NeuralDriver* nd = world.Get<NeuralDriver>(e);
                const NeuralNetwork* nn = nd ? ctx.assets->Get(nd->model) : nullptr;
                if (nn && !nn->isFallback) {
                    controls = ComputeNeuralControls(state, *physics, *nn, car, *world.Get<NeuralDriver>(e),
                                                     physics->GetTransform(rb.body), physics->GetLinearVelocity(rb.body), time.fixedDeltaTime);
                    break;
                }
                [[fallthrough]]; // model missing -> steering-behaviour AI
            }
            case DriverKind::AI: {
                AiDriver* ai = world.Get<AiDriver>(e);
                const WorldTransform* wt = world.Get<WorldTransform>(e);
                const CarSpec* spec = world.Get<CarSpec>(e);
                if (ai && wt && spec) {
                    const AiContext actx{state.track, *physics, world, time.fixedDeltaTime};
                    controls = ComputeAiControls(actx, e, car, *ai, *spec, physics->GetTransform(rb.body), physics->GetLinearVelocity(rb.body));
                }
                break;
            }
            default: break;
            }
            if (frozen) { controls = CarControls{}; } // hold still on the grid (brake at standstill would mean reverse)
        }
    });
}

void StepCars(EngineContext& ctx, GameState& state, World& world, const FrameTime& time) {
    IPhysicsWorld* physics = ctx.services->Get<IPhysicsWorld>();
    if (!physics) { return; }
    const RaceState* race = world.GetResource<RaceState>();
    const bool arcade = race && race->mode == GameMode::Arcade;
    world.Each<Car, CarControls, CarSpec, RigidBody>([&](Entity e, Car& car, CarControls& c, CarSpec& spec, RigidBody& rb) {
        SurfaceInfo surface = SurfaceAt(state.track, car.lateral);
        if (arcade) {
            surface = ArcadeSurface(surface);
            if (const ArcadeCar* a = world.Get<ArcadeCar>(e); a && a->spinTimer > 0.0f) { surface.gripScale *= 0.3f; } // spinning out
        }
        StepCarDynamics(*physics, rb.body, spec, c, surface, car, time.fixedDeltaTime);
    });
}

void UpdateProgress(EngineContext& ctx, GameState& state, World& world, const FrameTime& time) {
    RaceState* race = world.GetResource<RaceState>();
    IPhysicsWorld* physics = ctx.services->Get<IPhysicsWorld>();
    if (!race || !physics) { return; }
    const float dt = time.fixedDeltaTime;
    const float length = state.track.Length();

    if (race->phase == RacePhase::Countdown) {
        const float before = race->countdown;
        race->countdown -= dt;
        if (std::ceil(before) != std::ceil(race->countdown)) {
            ctx.events->Enqueue(RaceBeepEvent{race->countdown <= 0.0f});
        }
        if (race->countdown <= 0.0f) { race->phase = RacePhase::Racing; ctx.events->Enqueue(RaceStartedEvent{}); }
        return;
    }
    if (race->phase == RacePhase::Racing) { race->raceTime += dt; }

    world.Each<Car, RigidBody>([&](Entity e, Car& car, RigidBody& rb) {
        const Transform2D pose = physics->GetTransform(rb.body);
        const TrackProjection p = state.track.Project(pose.position, car.trackIndex);
        const float before = car.distanceOnLap;
        car.trackIndex = p.index;
        car.lateral = p.lateral;
        car.distanceOnLap = p.distance;
        car.onGrass = !state.track.IsOnRoad(p);
        if (car.wallHitTimer > 0.0f) { car.wallHitTimer -= dt; }

        if (before > length * 0.75f && p.distance < length * 0.25f) { // crossed the line forwards
            car.lap += 1;
            // Only a lap number never reached before is a new lap. Drifting back over the line (start-line
            // jostling, a spin) and driving forward again just restores the count - it must not record a
            // 5-second "lap" or restart the lap timer.
            const bool newLap = car.lap > car.highestLap;
            car.highestLap = std::max(car.highestLap, car.lap);
            if (newLap && car.lap >= 1) {
                const float lapTime = race->raceTime - car.lapStartTime;
                car.lastLapTime = lapTime;
                if (car.bestLapTime <= 0.0f || lapTime < car.bestLapTime) { car.bestLapTime = lapTime; }
                ctx.events->Enqueue(LapCompletedEvent{e, car.lap, lapTime});
            }
            if (newLap) { car.lapStartTime = race->raceTime; }
            if (car.lap >= race->totalLaps && !car.finished && race->phase == RacePhase::Racing) {
                car.finished = true;
                // Hand the car to the autopilot at a relaxed pace for the cool-down lap.
                if (AiDriver* ai = world.Get<AiDriver>(e)) { ai->skill *= 0.6f; ai->aggression = 0.0f; }
                else if (car.driver != DriverKind::External) { world.Add<AiDriver>(e, AiDriver{.skill = 0.55f, .aggression = 0.0f}); }
                car.finishTime = race->raceTime;
                ++race->finishedCount;
                if (ArcadeCar* a = world.Get<ArcadeCar>(e)) { a->score += 1500 / race->finishedCount; }
                ctx.events->Enqueue(CarFinishedEvent{e, race->finishedCount});
            }
        } else if (before < length * 0.25f && p.distance > length * 0.75f) { // crossed backwards
            car.lap -= 1;
        }
        car.raceDistance = static_cast<float>(car.lap) * length + car.distanceOnLap;

        const Vec2 v = physics->GetLinearVelocity(rb.body);
        car.wrongWayTimer = (v.Dot(p.tangent) < -2.0f) ? car.wrongWayTimer + dt : 0.0f;
    });

    // Positions: finished cars by finish time, then by distance covered.
    std::vector<std::pair<Entity, const Car*>> order;
    world.Each<Car>([&](Entity e, Car& c) { order.emplace_back(e, &c); });
    std::ranges::sort(order, [](const auto& a, const auto& b) {
        if (a.second->finished != b.second->finished) { return a.second->finished; }
        if (a.second->finished) { return a.second->finishTime < b.second->finishTime; }
        return a.second->raceDistance > b.second->raceDistance;
    });
    for (std::size_t i = 0; i < order.size(); ++i) { const_cast<Car*>(order[i].second)->place = static_cast<std::uint8_t>(i + 1); }

    if (race->phase == RacePhase::Racing && race->finishedCount >= race->carCount) {
        race->phase = RacePhase::Finished;
        ctx.events->Enqueue(RaceFinishedEvent{});
    }
}

} // namespace

void RegisterGameSystems(EngineContext& ctx) {
    EngineContext c = ctx;
    auto state = [c]() mutable -> GameState& { return StateFor(c); };
    ctx.scheduler->Add("Turbo.Controls", Phase::FixedUpdate, [c, state](World& w, const FrameTime& t) mutable {
        UpdateControls(c, state(), w, t);
    }, ctx.owner, 10);
    ctx.scheduler->Add("Turbo.CarDynamics", Phase::FixedUpdate, [c, state](World& w, const FrameTime& t) mutable {
        StepCars(c, state(), w, t);
    }, ctx.owner, 20);
    ctx.scheduler->Add("Turbo.Progress", Phase::FixedUpdate, [c, state](World& w, const FrameTime& t) mutable {
        UpdateProgress(c, state(), w, t);
    }, ctx.owner, PhysicsModule::kStepOrder + 10); // after the physics step
    RegisterArcadeSystems(ctx);
    ctx.scheduler->Add("Turbo.RlBridge", Phase::FixedUpdate, [c, state](World& w, const FrameTime& t) mutable {
        UpdateRlChannels(c, state(), w, t);
    }, ctx.owner, PhysicsModule::kStepOrder + 20);

    // Gameplay reactions to physics events: wall hits play a crash sound and mark the car.
    ctx.events->Subscribe<CollisionEnterEvent>([c](const CollisionEnterEvent& e) mutable {
        World& world = *c.world;
        const bool aIsCar = world.Has<Car>(e.contact.a), bIsCar = world.Has<Car>(e.contact.b);
        if (!aIsCar && !bIsCar) { return; }
        const bool wall = world.Has<TrackBody>(e.contact.a) || world.Has<TrackBody>(e.contact.b);
        if (e.contact.approachSpeed < 2.5f) { return; }
        for (Entity car : {e.contact.a, e.contact.b}) {
            if (Car* cc = world.Get<Car>(car)) { cc->wallHitTimer = wall ? 0.6f : 0.3f; }
        }
        c.events->Publish(CarImpactEvent{aIsCar ? e.contact.a : e.contact.b, e.contact.point, e.contact.approachSpeed, wall});
    }, ctx.owner);
}

} // namespace turbo
