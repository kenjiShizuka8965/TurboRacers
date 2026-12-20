#!/usr/bin/env python3
"""Regression test: an agent car parks on pole (no input) and every AI car must get past it.

    python tools/eval_blocking.py [zig-out/bin] [--seeds 11 42 7 1]
Fails (exit 1) if any AI car has covered less than 600 m after 40 s.
"""
import argparse, ctypes, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from turbo_env import TurboEnv

STRIDE = 14

def run(bin_dir, seed, cars=6):
    env = TurboEnv(bin_dir, cars=cars, laps=3, agent_cars=1, frame_skip=1, hz=60)
    env.reset(seed=seed)
    buf = (ctypes.c_float * (cars * STRIDE))()
    while env.lib.macro_sim_time(env.sim) < 40.0:
        env._write("car0.action", [0.0, 0.0, 0.0])
        env.lib.macro_sim_step(env.sim, 1)
    env.lib.macro_sim_read(env.sim, b"cars.state", buf, cars * STRIDE)
    env.close()
    return [buf[i * STRIDE] for i in range(1, cars)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bin", nargs="?", default=os.path.join(os.path.dirname(__file__), "..", "zig-out", "bin"))
    ap.add_argument("--seeds", nargs="*", type=int, default=[11, 42, 7, 1])
    a = ap.parse_args()
    ok = True
    for s in a.seeds:
        d = run(a.bin, s)
        passed = all(x > 600 for x in d)
        ok &= passed
        print(f"seed {s:4d}: AI distance after 40 s: {' '.join(f'{x:6.0f}' for x in d)}  {'OK' if passed else 'BLOCKED'}")
    sys.exit(0 if ok else 1)
