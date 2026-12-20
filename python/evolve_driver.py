#!/usr/bin/env python3
"""Population-based training ("neuroevolution") of Turbo Racers drivers.

    python python/evolve_driver.py --bin zig-out/bin --init assets/models/driver.mnn --out assets/models/driver_evolved.mnn

A population of P networks (4-8) races *together* in one headless simulation: every car on the grid is an
external agent driven by a different set of weights. After each generation the fittest networks survive
unchanged (elitism), and the rest of the population is refilled with their children: neuron-wise crossover
of two parents plus Gaussian weight noise. Repeat.

Fitness = distance covered in the episode, minus penalties for time on the grass and for wall hits (both
taken from the game's reward channel), averaged over several races per generation. Grid slots are rotated
between those races, because starting at the front is worth a few metres.

The starting population is the imitation-learned model (train_driver.py) plus mutated copies, so evolution
refines a driver that already works instead of searching from scratch. Only numpy is needed (no gradients).
"""
import argparse, ctypes, os, random, struct, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from turbo_env import TurboEnv, OBS_SIZE, ACT_SIZE

TELEMETRY_STRIDE = 14


# ---------------------------------------------------------------- MNN1 model files (same format as the game)
def load_mnn(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"MNN1":
        raise ValueError(f"{path}: not an MNN1 file")
    (count,), pos, layers = struct.unpack_from("<I", data, 4), 8, []
    for _ in range(count):
        n_in, n_out, act = struct.unpack_from("<III", data, pos); pos += 12
        w = np.frombuffer(data, "<f4", n_in * n_out, pos).reshape(n_out, n_in).copy(); pos += 4 * n_in * n_out
        b = np.frombuffer(data, "<f4", n_out, pos).copy(); pos += 4 * n_out
        layers.append((w, b))
    return layers


def save_mnn(layers, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"MNN1" + struct.pack("<I", len(layers)))
        for i, (w, b) in enumerate(layers):
            f.write(struct.pack("<III", w.shape[1], w.shape[0], 1 if i < len(layers) - 1 else 0))
            f.write(w.astype("<f4").tobytes() + b.astype("<f4").tobytes())


def act_batch(population, assignment, obs):
    """obs: (P, 21). assignment[agent] = index of the network driving that agent. Returns (P, 3) actions."""
    out = np.zeros((len(obs), ACT_SIZE), dtype=np.float32)
    for agent, net in enumerate(assignment):
        h = obs[agent]
        layers = population[net]
        for i, (w, b) in enumerate(layers):
            h = w @ h + b
            if i < len(layers) - 1:
                h = np.tanh(h)
        throttle, steer, brake = 1 / (1 + np.exp(-h[0])), np.tanh(h[1]), 1 / (1 + np.exp(-h[2]))
        if brake < 0.1:
            brake = 0.0
        if obs[agent][9] * 80.0 < 1.0:  # same rule as the game's NeuralDriver: a held brake at rest would reverse
            brake = 0.0
        out[agent] = (throttle, steer, brake)
    return out


# ---------------------------------------------------------------- variation operators
def mutate(layers, sigma, rng):
    """Gaussian noise scaled to each layer's own weight spread (so every layer moves by a similar fraction)."""
    child = []
    for w, b in layers:
        scale = float(np.std(w)) + 1e-3
        child.append((w + rng.normal(0, sigma * scale, w.shape).astype(np.float32),
                      b + rng.normal(0, sigma * scale, b.shape).astype(np.float32)))
    return child


def crossover(a, b, rng):
    """Neuron-wise uniform crossover: each output neuron (row + bias) comes whole from one parent, so hidden
    features are not torn apart."""
    child = []
    for (wa, ba), (wb, bb) in zip(a, b):
        take_a = rng.random(wa.shape[0]) < 0.5
        child.append((np.where(take_a[:, None], wa, wb).astype(np.float32), np.where(take_a, ba, bb).astype(np.float32)))
    return child


# ---------------------------------------------------------------- evaluation
class Arena:
    """One headless simulation in which every grid slot is an external agent."""

    def __init__(self, bin_dir, cars, hz=60.0, frame_skip=2, ai_opponents=0):
        # `cars` networks race; `ai_opponents` steering-behaviour cars start behind them as traffic.
        self.cars, self.frame_skip, self.ai = cars, frame_skip, ai_opponents
        self.env = TurboEnv(bin_dir, cars=cars + ai_opponents, laps=50, agent_cars=cars, hz=hz, frame_skip=frame_skip)
        self.lib, self.sim = self.env.lib, self.env.sim
        self.obs_buf = (ctypes.c_float * OBS_SIZE)()
        self.act_buf = (ctypes.c_float * ACT_SIZE)()
        self.one = (ctypes.c_float * 1)()
        self.tel = (ctypes.c_float * ((cars + ai_opponents) * TELEMETRY_STRIDE))()
        self.names = [(f"car{i}.obs".encode(), f"car{i}.action".encode(), f"car{i}.reward".encode()) for i in range(cars)]

    def observe(self):
        obs = np.zeros((self.cars, OBS_SIZE), dtype=np.float32)
        for i, (o, _, _) in enumerate(self.names):
            self.lib.macro_sim_read(self.sim, o, self.obs_buf, OBS_SIZE)
            obs[i] = self.obs_buf
        return obs

    def race(self, population, assignment, seed, seconds):
        """Runs one race; returns per-agent (distance, penalty)."""
        self.env._write("game.config", [self.cars + self.ai, 50, self.cars, 0, 0, 0])
        self.lib.macro_sim_reset(self.sim, seed)
        self.lib.macro_sim_step(self.sim, 1)
        penalty = np.zeros(self.cars)
        decisions = int(seconds * 60 / self.frame_skip)
        for _ in range(decisions):
            actions = act_batch(population, assignment, self.observe())
            for i, (_, a, _) in enumerate(self.names):
                self.act_buf[0], self.act_buf[1], self.act_buf[2] = actions[i]
                self.lib.macro_sim_write(self.sim, a, self.act_buf, ACT_SIZE)
            for _ in range(self.frame_skip):
                self.lib.macro_sim_step(self.sim, 1)
                for i, (_, _, r) in enumerate(self.names):
                    self.lib.macro_sim_read(self.sim, r, self.one, 1)
                    # The reward channel already penalises grass (-0.03/step) and wall hits; keep only the
                    # negative part here - progress is measured directly below.
                    penalty[i] += min(0.0, self.one[0])
        self.lib.macro_sim_read(self.sim, b"cars.state", self.tel, self.cars * TELEMETRY_STRIDE)
        distance = np.array([self.tel[i * TELEMETRY_STRIDE] for i in range(self.cars)])
        on_grass = np.array([self.tel[i * TELEMETRY_STRIDE + 5] for i in range(self.cars)])
        return distance, penalty, on_grass


GRASS_COST = 25.0    # metres of score lost per second on the grass
STUCK_COST = 1500.0  # a car that stops making progress for 5 s is as bad as losing over a lap


def benchmark(bin_dir, layers, seeds, seconds=90):
    """Single network against the built-in AI (the setting the game uses), per seed:
    distance after `seconds` minus penalties for grass time and for getting stuck. Speed alone would
    select reckless drivers that are fast on most tracks and crash on the tight ones."""
    env = TurboEnv(bin_dir, cars=6, laps=50, agent_cars=1, hz=60, frame_skip=2)
    out = []
    for s in seeds:
        env._write("game.config", [6, 50, 1, 0, 0, 3])
        obs = env.reset(seed=s)
        grass_steps, last_progress, last_distance, stuck = 0, 0, -1e9, False
        for step in range(int(seconds * 30)):
            a = act_batch([layers], [0], np.asarray([obs], dtype=np.float32))[0]
            obs, _, _, _ = env.step(list(map(float, a)))
            grass_steps += obs[20] > 0.5
            if step % 30 == 0:
                distance = env.telemetry(6)[3][0]
                if distance > last_distance + 5.0:
                    last_progress, last_distance = step, distance
                elif step - last_progress > 150:  # 5 s without 5 m of progress
                    stuck = True
        distance = env.telemetry(6)[3][0]
        out.append(distance - GRASS_COST * grass_steps / 30.0 - (STUCK_COST if stuck else 0.0))
    env.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--bin", default=os.path.join(here, "..", "zig-out", "bin"))
    ap.add_argument("--init", default=os.path.join(here, "..", "assets", "models", "driver.mnn"))
    ap.add_argument("--out", default=os.path.join(here, "..", "assets", "models", "driver_evolved.mnn"))
    ap.add_argument("--population", type=int, default=8, help="networks per generation = cars on the grid (4-8)")
    ap.add_argument("--ai-opponents", type=int, default=0, help="steering-behaviour cars added as traffic (population + AI <= 8)")
    ap.add_argument("--elite", type=int, default=2, help="best networks copied unchanged into the next generation")
    ap.add_argument("--generations", type=int, default=60)
    ap.add_argument("--races", type=int, default=3, help="races per generation (grid slots rotated between them)")
    ap.add_argument("--seconds", type=float, default=45.0, help="length of each race")
    ap.add_argument("--sigma", type=float, default=0.05, help="mutation strength (fraction of each layer's weight spread)")
    ap.add_argument("--grass-penalty", type=float, default=0.5, help="metres lost per unit of negative reward")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--validate-every", type=int, default=5, help="benchmark the champion against the AI every N generations")
    a = ap.parse_args()
    if not 2 <= a.population <= 8:
        sys.exit("--population must be between 2 and 8 (the game supports 8 cars)")
    rng = np.random.default_rng(a.seed)
    random.seed(a.seed)

    parent = load_mnn(a.init)
    population = [parent] + [mutate(parent, a.sigma, rng) for _ in range(a.population - 1)]
    if a.population + a.ai_opponents > 8:
        sys.exit("--population + --ai-opponents must be at most 8 (the game supports 8 cars)")
    arena = Arena(a.bin, a.population, ai_opponents=a.ai_opponents)
    # Three disjoint track sets: training (evolution), validation (choosing which champion to keep) and
    # the final test the game's benchmark uses (tools/eval_ai.py seeds 1-7), which evolution never sees.
    train_seeds, validation_seeds = list(range(200, 400)), list(range(11, 23))
    sigma = a.sigma
    print(f"population {a.population}, elite {a.elite}, {a.races} races x {a.seconds:.0f} s per generation", flush=True)
    base = benchmark(a.bin, parent, validation_seeds)
    best_score, best_layers = float(np.mean(base)), parent
    print(f"initial model vs AI on validation tracks, distance in 90 s: mean {best_score:.0f}", flush=True)
    start = time.time()
    for gen in range(a.generations):
        fitness = np.zeros(a.population)
        grass = np.zeros(a.population)
        for race in range(a.races):
            # Rotate who starts where, so no network keeps the pole position.
            assignment = [(k + race * 3 + gen) % a.population for k in range(a.population)]
            distance, penalty, on_grass = arena.race(population, assignment, random.choice(train_seeds), a.seconds)
            for agent, net in enumerate(assignment):
                fitness[net] += distance[agent] + a.grass_penalty * penalty[agent] * 100.0 - 30.0 * on_grass[agent]
                grass[net] += on_grass[agent]
        fitness /= a.races
        order = np.argsort(-fitness)
        ranked = [population[i] for i in order]
        # Next generation: elites unchanged + children of the top half.
        parents = ranked[: max(a.elite, a.population // 2)]
        nxt = ranked[: a.elite]
        while len(nxt) < a.population:
            pa, pb = random.choice(parents), random.choice(parents)
            child = crossover(pa, pb, rng) if pa is not pb else pa
            nxt.append(mutate(child, sigma, rng))
        population = nxt
        sigma = max(0.01, sigma * 0.985)  # anneal the mutation strength
        print(f"gen {gen:3d}: best {fitness[order[0]]:7.1f}  median {np.median(fitness):7.1f}  worst {fitness[order[-1]]:7.1f} "
              f"| sigma {sigma:.3f} | {time.time() - start:5.0f}s", flush=True)
        if (gen + 1) % a.validate_every == 0 or gen == a.generations - 1:
            # Racing a pack of siblings is a noisy proxy for racing the game's AI: keep whichever champion
            # does best against the AI on the validation tracks (a hall of fame of one).
            score = float(np.mean(benchmark(a.bin, population[0], validation_seeds)))
            kept = score > best_score
            if kept:
                best_score, best_layers = score, population[0]
                save_mnn(best_layers, a.out)
            print(f"   champion vs AI (validation): mean {score:.0f} m | best so far {best_score:.0f} "
                  f"(initial {np.mean(base):.0f}){' -> saved ' + a.out if kept else ''}", flush=True)
    if best_layers is parent:
        print("no champion beat the initial model on the validation tracks; nothing saved", flush=True)


if __name__ == "__main__":
    main()
