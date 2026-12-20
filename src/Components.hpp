#pragma once
// Turbo Racers ECS data. Everything here is plain, trivially copyable data owned by the engine's
// World, so the game library can be hot-reloaded mid-race without losing state.
#include <cstdint>
#include "macro/core/Ecs.hpp"
#include "macro/core/Math.hpp"
#include "macro/physics/IPhysicsWorld.hpp"

namespace turbo {

using macro::Entity;
using macro::Vec2;

/// Who produces this car's controls.
enum class DriverKind : std::uint8_t { Player, AI, External, Neural };

/// Normalised driving controls - identical for human, AI and RL drivers.
struct CarControls {
    float throttle = 0.0f;  ///< 0..1
    float brake = 0.0f;     ///< 0..1
    float steer = 0.0f;     ///< -1 (left) .. +1 (right)
    bool handbrake = false;
};

/// Physical parameters (SI units).
struct CarSpec {
    float mass = 1100.0f;          ///< kg
    float length = 4.2f;           ///< m
    float width = 1.9f;            ///< m
    float cgToFront = 1.25f;       ///< m, centre of gravity to front axle
    float cgToRear = 1.35f;        ///< m
    float engineForce = 9500.0f;   ///< N at full throttle
    float brakeForce = 14000.0f;   ///< N
    float maxSteer = 0.55f;        ///< rad
    float corneringFront = 9.0f;   ///< lateral force per rad of slip, as multiple of axle load
    float corneringRear = 9.5f;
    float grip = 1.25f;            ///< tyre friction coefficient on asphalt
    float drag = 0.42f;            ///< aerodynamic: F = drag * v^2
    float rollingResistance = 12.0f;
    float topSpeed = 78.0f;        ///< m/s (~280 km/h) soft limit
    float trackHalfWidth = 0.78f;  ///< m, centre line to the middle of each tyre
    float cgHeight = 0.45f;        ///< m, for load transfer
    float brakeBiasFront = 0.62f;  ///< share of brake force on the front axle
    float reverseSpeed = 9.0f;     ///< m/s, reverse gear top speed
    float gearChangeDelay = 0.35f; ///< s of holding brake at a standstill before reverse engages
};

/// Runtime state of a car.
struct Car {
    std::uint8_t index = 0;
    DriverKind driver = DriverKind::AI;
    macro::Color color{};
    float speed = 0.0f;            ///< m/s along heading
    float slip = 0.0f;             ///< 0..1 how much the tyres are sliding (audio/visual)
    float steerAngle = 0.0f;       ///< current wheel angle (rad), rate limited
    bool reverseGear = false;      ///< in reverse: brake pedal drives backwards, throttle brakes
    float gearTimer = 0.0f;        ///< how long the gear-change condition has held
    float accelLong = 0.0f;        ///< smoothed body-frame acceleration (m/s^2), drives load transfer
    float accelLat = 0.0f;
    macro::Vec2 lastVelocity{};
    bool onGrass = false;
    // track progress
    std::uint32_t trackIndex = 0;  ///< nearest centre-line sample (search hint)
    float lateral = 0.0f;          ///< signed distance from centre line (m, + = left)
    float distanceOnLap = 0.0f;    ///< arc length since the start line (m)
    std::int32_t lap = 0;          ///< completed laps
    std::int32_t highestLap = -1;  ///< highest value `lap` has reached (re-crossing after reversing is not a new lap)
    float raceDistance = 0.0f;     ///< lap * length + distanceOnLap (for positions and RL reward)
    float lapStartTime = 0.0f;
    float lastLapTime = 0.0f;
    float bestLapTime = 0.0f;
    std::uint8_t place = 0;
    bool finished = false;
    float finishTime = 0.0f;
    float wallHitTimer = 0.0f;     ///< >0 shortly after a wall impact
    float wrongWayTimer = 0.0f;
};

/// Steering-behaviour parameters for AI drivers (from the Games AI course).
struct AiDriver {
    float skill = 0.9f;            ///< multiplies the target cornering speed
    float lookAhead = 18.0f;       ///< m, path-following carrot distance (grows with speed)
    float lineOffset = 0.0f;       ///< preferred lateral offset (m), varies per driver
    float wanderPhase = 0.0f;
    float wanderStrength = 0.8f;   ///< m of lateral wander
    float separationRadius = 7.0f; ///< m
    float avoidRange = 20.0f;      ///< m, look-ahead distance for car avoidance
    float aggression = 0.5f;       ///< 0 cautious .. 1 aggressive overtaking
    float stuckTimer = 0.0f;
    float reverseTimer = 0.0f;
    // last decision (telemetry / debugging)
    float debugAlpha = 0.0f, debugBeta = 0.0f, debugTargetSpeed = 0.0f;
};

/// Reinforcement-learning bookkeeping for externally driven cars.
struct RlAgent {
    std::uint8_t index = 0;            ///< agent number: channels are named agent-relative, car{index}.*
    float previousRaceDistance = 0.0f;
    float episodeReward = 0.0f;
    std::uint32_t stepsSinceProgress = 0;
    float lastThrottle = 0.0f; ///< previous action fed back as an observation (openpilot style)
    float lastSteer = 0.0f;
    bool done = false;
};

// ---- Arcade mode -------------------------------------------------------------------------------------------------
/// Sim = the realistic race. Arcade = forgiving handling, item crates, weapons, health and lives.
enum class GameMode : std::uint8_t { Sim, Arcade };

/// What a car can hold. Each is a legally distinct cousin of a kart-racer classic.
enum class ItemKind : std::uint8_t { None, Nitro, Oil, Rocket, Seeker, Shield, Count };

/// Arcade state of a car: health, lives, the held item and timed effects.
struct ArcadeCar {
    float health = 100.0f;
    std::int8_t lives = 3;
    ItemKind item = ItemKind::None;
    float rollTimer = 0.0f;    ///< >0 while the crate "roulette" spins; the item is usable when it reaches 0
    float holdTimer = 0.0f;    ///< how long the item has been held (AI decides when to use it)
    float boostTimer = 0.0f;   ///< nitro
    float spinTimer = 0.0f;    ///< spinning out (oil, hits): little grip, no control
    float shieldTimer = 0.0f;  ///< immune to damage
    float invulnTimer = 0.0f;  ///< after a respawn
    float wreckTimer = 0.0f;   ///< >0 while wrecked (frozen, explosion), then respawn
    float flashTimer = 0.0f;   ///< damage flash
    bool out = false;          ///< no lives left
    bool useQueued = false;    ///< the player pressed "use item" this frame (read by the fixed step)
    std::uint16_t hitsDealt = 0;
    std::int32_t score = 0;    ///< hits 100, wrecking a car +400, crates 10, finishing 1500 / place
};

/// A floating crate that hands out a random item (Box2D sensor; destroyed when taken, respawns later).
struct ItemCrate { float spin = 0.0f; };
/// Where a taken crate comes back, and when.
struct CrateRespawn { Vec2 position{}; float timer = 0.0f; };

/// A rocket (bounces off walls) or a seeker (follows the track to the car ahead).
struct Projectile {
    ItemKind kind = ItemKind::Rocket;
    Entity owner{};
    Entity target{};
    float life = 6.0f;
    float speed = 95.0f;          ///< m/s, kept constant (bounces only change the direction)
    std::uint32_t trackIndex = 0; ///< seeker: track search hint
    std::uint8_t bounces = 0;
};

/// Oil dropped behind a car: whoever drives over it spins out.
struct OilSlick { Entity owner{}; float life = 40.0f; float armTimer = 0.6f; };

/// Marks the entity that owns the static track walls.
struct TrackBody {};

enum class RacePhase : std::uint8_t { Countdown, Racing, Finished };

/// World resource (singleton) describing the race.
struct RaceState {
    std::uint64_t trackSeed = 1;
    GameMode mode = GameMode::Sim;
    bool gameOver = false;   ///< arcade: the player has no lives left
    RacePhase phase = RacePhase::Countdown;
    float countdown = 3.0f;
    float raceTime = 0.0f;
    std::int32_t totalLaps = 3;
    std::uint8_t carCount = 6;
    std::uint8_t finishedCount = 0;
    Entity player{};
    bool showSpeedGuide = true;
    bool paused = false;
    bool autopilot = false; ///< player's car driven by the AI (demo mode)
    bool showGizmos = false; ///< F3: whiskers + a live view of the driver network
    bool mouseDrive = false; ///< MMB: the car chases the mouse pointer
    bool mouseReverse = false; ///< pointer is in the rear cone: reversing towards it
    macro::Vec2 mouseTarget{}; ///< pointer in world space (for the HUD line)
};

} // namespace turbo
