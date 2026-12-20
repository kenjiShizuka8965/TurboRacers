# Turbo Racers

A top-down racing game built on **MacroEngine**: procedurally generated circuits, realistic-ish handling, five AI opponents driven by steering behaviours, and a headless API for training reinforcement-learning opponents.

## Play

```
python tools/gen_assets.py        # low-fi sprites + synthesised sounds (already committed)
zig build run                     # desktop (Windows / Linux / macOS); or run zig-out/bin/TurboRacers directly
zig build web                     # browser build in zig-out/web (WebAssembly, no Emscripten)
python -m http.server -d zig-out/web 8000      # then open http://localhost:8000
                                  # URL options: ?seed=123&laps=1&cars=6&neural=2
```

**The engine** is a Zig package (`build.zig.zon`): the first `zig build` downloads the pinned MacroEngine commit
from GitHub and checks it by hash; only the engine modules the game uses are compiled (`host_modules` in
`build.zig`). Working on the engine too? Build against your checkout: `zig build --fork=../MacroEngine`.
Newer engine: `zig fetch --save=macro_engine https://github.com/kenjiShizuka8965/Macro/archive/<commit>.tar.gz`.

**Visual Studio (Windows, MSVC, C++20).** Keep `MacroEngine` and `TurboRacers` side by side, then:

```
python ..\MacroEngine\tools\vs\generate_vs.py --game .      # writes vs\TurboRacers.sln (works in VS 2019, 2022 and 2026)
```

Open `vs\TurboRacers.sln`, choose Debug or Release (x64) and press F5. `TurboRacers` (the host) is the startup project; it builds the engine libraries and `turbo_racers.dll`, and copies `assets\` into `vs\bin\<Configuration>\`.

The game lives in a shared library loaded by the engine host. Keep the game running and run `zig build --watch` in another terminal: every rebuild is hot-reloaded and the race continues.

**Modes.** The start menu offers **SIM RACE** (the realistic car model) and **ARCADE**: grippier, more powerful cars, forgiving grass, and item crates on the track. A crate gives a random item, with better items for cars further back:

| Item | Effect |
|---|---|
| Nitro | a burst of extra thrust |
| Oil slick | dropped behind you; whoever drives over it spins out |
| Rocket | fires straight ahead and bounces off walls up to three times |
| Seeker | follows the track and homes in on the car one place ahead |
| Shield | blocks all damage for five seconds |

Rockets, seekers, oil and hard wall hits cost health. At zero health the car is wrecked and respawns on the track, losing one of three lives. With no lives left it is game over (opponents are knocked out of the race).

**Controls**

| Action | Keyboard | Gamepad | Mouse |
|---|---|---|---|
| Throttle / brake (hold brake when stopped = reverse) | W / S or arrows | right / left trigger | middle click toggles mouse drive: the car chases the pointer, distance = throttle, pointer behind the car = reverse |
| Steer | A / D or arrows | left stick | (mouse drive) |
| Handbrake | Space | South (A / Cross) | |
| Use item (arcade) | E or Left Shift | shoulder buttons | right click |
| Reset car to track | R | North (Y / Triangle) | |
| Toggle speed guide | G | West (X / Square) | |
| Pause menu: volumes, fullscreen, guide, gizmos, autopilot, new track, quit | Esc or P (arrows + Enter in the menu) | Start (D-pad / stick + Cross, Circle = back) | hover + click |
| Autopilot (the neural network drives your car) | F2 | right stick click | |
| Gizmos: whiskers + live network view | F3 | left stick click | |
| New track | F5 | Back / Select | |
| Fullscreen | F11; Ctrl+Cmd+F on macOS; Alt+Enter everywhere | | |

Menu settings are saved to `user/settings.txt` next to the game. Engine options (window size, fullscreen, threads, ...): `TurboRacers --help`.

## How it works

| File | Contents |
|---|---|
| `src/Track.*` | seeded circuit generation (spline, smoothing, validation), lap speed profile v = sqrt(mu g / kappa) with braking/acceleration passes |
| `src/CarPhysics.*` | four-wheel tyre model (per-tyre load, slip angle, friction circle) plus a small gearbox, applied as forces at each contact patch through the engine's `IPhysicsWorld` (Box2D) |
| `src/AiDriver.*` | steering behaviours: Stanley path following, arrive, separation, avoidance, wander, recovery |
| `src/Race.*` | grid, controls (player / AI / external agent), laps, positions, collision reactions |
| `src/Presentation.*` | the track as one shader (distance-field texture), speed guide, HUD in compile-time canvas units, minimap, driver gizmos, synthesised engine/skid audio |
| `src/Menu.*` | pause menu (keyboard, gamepad, mouse): volumes, fullscreen, toggles, new track, quit; settings in `user://settings.txt` |
| `src/RlBridge.*` | observation / action / reward / expert channels for external agents, telemetry |
| `src/NeuralDriver.*` | neural opponents: MLP asset + game-registered loader, in-race inference (SIMD dense layers) |
| `tools/train/turbo_train.cpp` | C++ trainer: DAgger imitation, population evolution, benchmarks (`zig build train`) |
| `src/Game.cpp` | `MacroGetGameApi` entry point (load, hot reload, reset) |

## Tools and tests

```
zig build cartest                         # vehicle dynamics bench (0-100, top speed, braking, skidpad)
zig build train -- eval                   # AI benchmark over several seeds (pace, grass, stuck, DNF; C++)
python tools/eval_ai.py zig-out/bin       # the same benchmark in Python (reference)
python python/turbo_env.py zig-out/bin    # headless RL environment smoke test (heuristic policy)
zig build sim                             # headless run through the host
```

## Reinforcement learning

`python/turbo_env.py` is a Gym-style environment over `macro_sim`, using only the Python standard library:

- **Observation** (21 floats): 9 whiskers, speed, lateral offset, heading, curvature ahead, guide-speed error, distance to the next corner, previous controls, on-grass flag.
- **Action:** throttle 0..1, steer −1..1, brake 0..1.
- **Reward:** progress along the track, guide-speed matching, and penalties for grass, walls and steering jitter.

Neural drivers are trained in two stages, and by default 2 of the 5 opponents in the game are driven by the result (labelled *NN*). Training is done in C++ by `tools/train/turbo_train.cpp`, which links the headless simulation library directly and runs several simulations at once on the engine's job system:

1. `imitate`: **DAgger** imitation of the steering-behaviour AI. It is a small multi-layer network (21 → 64 → 64 → 3) with hand-written back-propagation and Adam. Each minibatch is split across the worker threads.
2. `evolve`: **population training**. 4–8 networks with different weights race each other at once. The fittest survive, and the rest are replaced by mutated children of the winners. Every few generations the champion is validated against the AI on held-out tracks. The races of a generation run in parallel.

Dense-layer maths uses the engine's SIMD kernels (`macro/core/Simd.hpp`: 8-wide vector extensions, which become SSE/AVX, NEON or WebAssembly SIMD128). The game's `NeuralNetwork::Forward` uses the same kernels.

```
zig build -Doptimize=fast
zig build train -- imitate --out /tmp/driver_dagger.mnn            # ~10 s on 2 cores
zig build train -- evolve --init /tmp/driver_dagger.mnn --out assets/models/driver.mnn --generations 120
zig build train -- bench --model assets/models/driver.mnn          # validation score (distance minus penalties)
zig build train -- eval                                            # full races with the installed model
```

`--threads N` sets the number of parallel simulations (default: all cores). The Python scripts (`python/train_driver.py` with tinygrad, `python/evolve_driver.py` with numpy) are kept as references, and `python/turbo_env.py` remains the Gym-style environment for experiments.

Several simulations can run in one Python process (each `TurboEnv` is independent), e.g. for parallel rollouts.
