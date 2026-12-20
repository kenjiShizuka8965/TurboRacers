#!/usr/bin/env python3
"""Train a neural Turbo Racers driver with tinygrad, then export it for the game.

    python python/train_driver.py --bin zig-out/bin --out assets/models/driver.mnn [--dagger 8] [--ppo 0]

Stage 1 - imitation (DAgger): the built-in steering-behaviour AI is queried as an *expert* for every state the
          learner visits (`car0.expert` channel); the policy is trained to match it on the aggregated data.
Stage 2 - reinforcement learning (optional, --ppo N): PPO fine-tuning on the game's reward channel.
          EXPERIMENTAL: implemented end-to-end but not yet tuned (it currently does not beat the imitation policy).
Export   - a tiny binary MLP ("MNN1") loaded by the game's NeuralNetwork asset loader (src/NeuralDriver.*).

Policy: 21 observations -> 64 tanh -> 64 tanh -> 3 outputs (throttle = sigmoid, steer = tanh, brake = sigmoid).
"""
import argparse, os, random, struct, sys, time
import numpy as np
from tinygrad import Tensor, nn, TinyJit
from tinygrad.helpers import Context
from tinygrad.nn.optim import Adam

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from turbo_env import TurboEnv, OBS_SIZE

HIDDEN = 64

class Policy:
    def __init__(self):
        self.l1, self.l2, self.l3 = nn.Linear(OBS_SIZE, HIDDEN), nn.Linear(HIDDEN, HIDDEN), nn.Linear(HIDDEN, 3)
        self.log_std = Tensor.full((3,), -1.0)
    def logits(self, x):
        return self.l3(self.l2(self.l1(x).tanh()).tanh())
    @staticmethod
    def squash(o):  # raw outputs -> (throttle, steer, brake)
        return Tensor.stack(o[:, 0].sigmoid(), o[:, 1].tanh(), o[:, 2].sigmoid(), dim=1)
    def params(self):
        return [self.l1.weight, self.l1.bias, self.l2.weight, self.l2.bias, self.l3.weight, self.l3.bias]
    def numpy_layers(self):
        return [(l.weight.numpy(), l.bias.numpy()) for l in (self.l1, self.l2, self.l3)]

def np_forward(layers, obs):
    h = np.asarray(obs, dtype=np.float32)
    for i, (w, b) in enumerate(layers):
        h = h @ w.T + b
        if i < len(layers) - 1:
            h = np.tanh(h)
    return h

def np_act(layers, obs):
    o = np_forward(layers, obs)
    return [float(1 / (1 + np.exp(-o[0]))), float(np.tanh(o[1])), float(1 / (1 + np.exp(-o[2])))]

def export(policy, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    layers = policy.numpy_layers()
    with open(path, "wb") as f:
        f.write(b"MNN1")
        f.write(struct.pack("<I", len(layers)))
        for i, (w, b) in enumerate(layers):
            act = 1 if i < len(layers) - 1 else 0  # 1 = tanh, 0 = linear (head squashing is fixed in the game)
            f.write(struct.pack("<III", w.shape[1], w.shape[0], act))
            f.write(w.astype("<f4").tobytes())
            f.write(b.astype("<f4").tobytes())
    print("exported", path, os.path.getsize(path), "bytes")

def make_env(bin_dir, seed, traffic):
    env = TurboEnv(bin_dir, cars=6 if traffic else 1, laps=3, agent_cars=1, hz=60, frame_skip=2, seed=seed)
    return env

CARS = 6

def start_episode(env, seed, slot):
    """New race with the learner on grid slot `slot` (so it sees traffic ahead and behind) and AI opponents."""
    env._write("game.config", [CARS, 3, 1, 0, 0, slot])
    obs = env.reset(seed=seed)
    env.slot = slot
    return obs

def collect(env, layers, beta, steps, seeds):
    """DAgger rollout: act with expert (prob beta) or learner, always record the expert label."""
    X, Y = [], []
    obs = start_episode(env, random.choice(seeds), random.randrange(CARS))
    for _ in range(steps):
        expert = env.expert()
        X.append(obs); Y.append(expert)
        action = expert if (layers is None or random.random() < beta) else np_act(layers, obs)
        obs, r, done, info = env.step(action)
        if done or info["race_time"] > 150:
            obs = start_episode(env, random.choice(seeds), random.randrange(CARS))
    return X, Y

def evaluate(env, layers, seeds, seconds=90, slot=3):
    out = []
    for s in seeds:
        obs = start_episode(env, s, slot)
        total, t0 = 0.0, None
        while True:
            obs, r, done, info = env.step(np_act(layers, obs))
            total += r
            if done or info["race_time"] >= seconds:
                break
        tel = env.telemetry(CARS)[env.slot]
        out.append((s, tel[0], total, done))
    return out

def train_bc(policy, opt, X, Y, iters=300, batch=1024):
    Xt, Yt = Tensor(np.asarray(X, dtype=np.float32)), Tensor(np.asarray(Y, dtype=np.float32))
    n = len(X)
    weights = Tensor([[1.0, 3.0, 1.0]])  # steering matters most
    @TinyJit
    def step(xb, yb):
        opt.zero_grad()
        loss = (((Policy.squash(policy.logits(xb)) - yb) ** 2) * weights).mean()
        loss.backward()
        opt.step()
        return loss.realize()
    loss = None
    with Context(TRAINING=1):
        for _ in range(iters):
            idx = Tensor(np.random.randint(0, n, size=batch).astype(np.int32))
            loss = step(Xt[idx].realize(), Yt[idx].realize())
    return float(loss.item())

class ValueNet:
    def __init__(self):
        self.l1, self.l2, self.l3 = nn.Linear(OBS_SIZE, HIDDEN), nn.Linear(HIDDEN, HIDDEN), nn.Linear(HIDDEN, 1)
    def __call__(self, x):
        return self.l3(self.l2(self.l1(x).tanh()).tanh())[:, 0]
    def params(self):
        return [self.l1.weight, self.l1.bias, self.l2.weight, self.l2.bias, self.l3.weight, self.l3.bias]
    def numpy_layers(self):
        return [(l.weight.numpy(), l.bias.numpy()) for l in (self.l1, self.l2, self.l3)]

def ppo(env, policy, iters, seeds, eval_seeds, rollout=8192, epochs=4, batch=1024, gamma=0.99, lam=0.95, clip=0.2):
    """PPO fine-tuning. The policy is a Gaussian over the *raw* (pre-squash) outputs; squashing is a fixed
    deterministic map, so probability ratios are unaffected by it."""
    value = ValueNet()
    policy.log_std = Tensor.full((3,), -1.6).contiguous().requires_grad_()
    popt = Adam(policy.params() + [policy.log_std], lr=1e-4)
    vopt = Adam(value.params(), lr=5e-4)

    @TinyJit
    def train_step(obs, raw, old_logp, adv, ret):
        popt.zero_grad(); vopt.zero_grad()
        mu = policy.logits(obs)
        std = policy.log_std.exp()
        logp = (-((raw - mu) ** 2) / (2 * std * std) - policy.log_std).sum(axis=1)
        ratio = (logp - old_logp).exp()
        pl = -Tensor.minimum(ratio * adv, ratio.clip(1 - clip, 1 + clip) * adv).mean()
        vl = ((value(obs) - ret) ** 2).mean()
        (pl + 0.5 * vl - 0.001 * policy.log_std.sum()).backward()
        popt.step(); vopt.step()
        return pl.realize(), vl.realize()

    obs = start_episode(env, random.choice(seeds), random.randrange(CARS))
    for it in range(iters):
        P, V = policy.numpy_layers(), value.numpy_layers()
        std = np.exp(policy.log_std.numpy())
        O, R, D, RAW, LOGP, VAL = [], [], [], [], [], []
        for _ in range(rollout):
            mu = np_forward(P, obs)
            raw = mu + std * np.random.randn(3).astype(np.float32)
            action = [float(1 / (1 + np.exp(-raw[0]))), float(np.tanh(raw[1])), float(1 / (1 + np.exp(-raw[2])))]
            v = float(np_forward(V, obs)[0])
            nobs, r, done, info = env.step(action)
            O.append(obs); RAW.append(raw); VAL.append(v); R.append(r); D.append(done)
            LOGP.append(float((-((raw - mu) ** 2) / (2 * std * std) - np.log(std)).sum()))
            obs = nobs
            if done or info["race_time"] > 150:
                obs = start_episode(env, random.choice(seeds), random.randrange(CARS)); D[-1] = True
        last_v = float(np_forward(V, obs)[0])
        adv = np.zeros(rollout, dtype=np.float32); gae = 0.0
        for t in reversed(range(rollout)):
            nv = last_v if t == rollout - 1 else VAL[t + 1]
            nonterm = 0.0 if D[t] else 1.0
            delta = R[t] + gamma * nv * nonterm - VAL[t]
            gae = delta + gamma * lam * nonterm * gae
            adv[t] = gae
        ret = adv + np.asarray(VAL, dtype=np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        Ot, RAWt = np.asarray(O, dtype=np.float32), np.asarray(RAW, dtype=np.float32)
        LOGPt = np.asarray(LOGP, dtype=np.float32)
        with Context(TRAINING=1):
            for _ in range(epochs):
                perm = np.random.permutation(rollout)
                for k in range(0, rollout - batch + 1, batch):
                    idx = perm[k:k + batch]
                    pl, vl = train_step(Tensor(Ot[idx]), Tensor(RAWt[idx]), Tensor(LOGPt[idx]), Tensor(adv[idx]), Tensor(ret[idx]))
        res = evaluate(env, policy.numpy_layers(), eval_seeds, seconds=60)
        dist = " ".join(f"{d:6.0f}m{'*' if dn else ''}" for _, d, _, dn in res)
        print(f"PPO {it}: mean step reward {np.mean(R):+.4f} std {np.exp(policy.log_std.numpy()).round(2)} | eval 60 s: {dist}", flush=True)
        obs = start_episode(env, random.choice(seeds), random.randrange(CARS))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=os.path.join(os.path.dirname(__file__), "..", "zig-out", "bin"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "assets", "models", "driver.mnn"))
    ap.add_argument("--dagger", type=int, default=8, help="DAgger iterations")
    ap.add_argument("--steps", type=int, default=6000, help="decision steps collected per iteration")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ppo", type=int, default=0, help="PPO fine-tuning iterations after imitation")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); Tensor.manual_seed(a.seed)

    train_seeds = list(range(100, 160))
    eval_seeds = [1, 7, 42]
    env = make_env(a.bin, 1, traffic=True)
    policy = Policy()
    opt = Adam(policy.params(), lr=1e-3)
    X, Y = [], []
    layers = None
    start = time.time()
    for it in range(a.dagger):
        beta = 1.0 if it == 0 else max(0.0, 0.5 ** it)
        x, y = collect(env, layers, beta, a.steps, train_seeds)
        X += x; Y += y
        loss = train_bc(policy, opt, X, Y)
        layers = policy.numpy_layers()
        res = evaluate(env, layers, eval_seeds, seconds=60)
        dist = " ".join(f"{d:6.0f}m{'*' if dn else ''}" for _, d, _, dn in res)
        print(f"DAgger {it}: beta={beta:.2f} data={len(X):6d} loss={loss:.4f} | eval distance in 60 s: {dist} | {time.time()-start:5.0f}s", flush=True)
    if a.ppo > 0:
        ppo(env, policy, a.ppo, train_seeds, eval_seeds)
    export(policy, a.out)

if __name__ == "__main__":
    main()
