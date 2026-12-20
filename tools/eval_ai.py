#!/usr/bin/env python3
"""Headless AI benchmark (cars 4 and 5 are neural by default; see --neural): runs AI races on several seeds and reports lap pace and driving quality.

    python tools/eval_ai.py [zig-out/bin] [--seeds 1 7 42 123] [--minutes 4]
"""
import argparse, ctypes, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from turbo_env import TurboEnv

def run(bin_dir, seed, minutes, cars=6, laps=3, hz=60, neural=-1):
    env = TurboEnv(bin_dir, cars=cars, laps=laps, agent_cars=1, hz=hz, frame_skip=1, seed=seed)
    env._write("game.config", [cars, laps, 0, 0, neural])
    env.lib.macro_sim_reset(env.sim, seed)
    n = cars * 14
    buf = (ctypes.c_float * n)()
    info = (ctypes.c_float * 4)()
    grass = [0] * cars
    stuck = [0] * cars
    slow_t = [0.0] * cars
    finish = [None] * cars
    steps = int(minutes * 60 * hz)
    dt = 1.0 / hz
    for step in range(steps):
        env.lib.macro_sim_step(env.sim, 1)
        env.lib.macro_sim_read(env.sim, b"cars.state", buf, n)
        t = step * dt
        for i in range(cars):
            d, v, lat, place, lap, on_grass, guide, curv = buf[i * 14:i * 14 + 8]
            if finish[i] is None:
                grass[i] += on_grass
                if lap >= laps:
                    finish[i] = t
                if abs(v) < 1.0 and t > 5:
                    slow_t[i] += dt
                    if slow_t[i] > 2.0:
                        stuck[i] += 1
                        slow_t[i] = -1e9  # count once per incident until it moves again
                elif abs(v) > 3.0:
                    slow_t[i] = 0.0
        if all(f is not None for f in finish):
            break
    env.lib.macro_sim_read(env.sim, b"race.info", info, 4)
    length = info[2]
    env.close()
    done = [f for f in finish if f is not None]
    grass_pct = [100.0 * grass[i] / max(1, (finish[i] or minutes * 60) * hz) for i in range(cars)]
    return length, finish, grass_pct, stuck

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bin", nargs="?", default=os.path.join(os.path.dirname(__file__), "..", "zig-out", "bin"))
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 7, 42, 123])
    ap.add_argument("--minutes", type=float, default=4.0)
    ap.add_argument("--neural", type=int, default=-1, help="neural opponents (-1 = game default: last 2 grid slots)")
    a = ap.parse_args()
    tot_finish, tot_grass, tot_stuck, dnf = [], [], 0, 0
    for s in a.seeds:
        length, finish, grass, stuck = run(a.bin, s, a.minutes, neural=a.neural)
        fin = [f for f in finish if f is not None]
        dnf += len(finish) - len(fin)
        tot_finish += fin
        tot_grass += grass
        tot_stuck += sum(stuck)
        best = min(fin) if fin else float("nan")
        avg_kmh = 3 * length / best * 3.6 if fin else 0
        spread = (max(fin) - min(fin)) if len(fin) > 1 else 0.0
        print(f"seed {s:4d} track {length:5.0f} m | winner {best:6.1f} s ({avg_kmh:5.1f} km/h avg) spread {spread:5.1f}s | "
              f"finished {len(fin)}/{len(finish)} | grass% {' '.join(f'{g:4.1f}' for g in grass)} | stuck {stuck}")
    print(f"SUMMARY mean finish {sum(tot_finish)/max(1,len(tot_finish)):.1f}s | mean grass {sum(tot_grass)/len(tot_grass):.1f}% | stuck {tot_stuck} | DNF {dnf}")
