"""Turbo Racers reinforcement-learning environment (ctypes binding to MacroEngine's macro_sim).

No dependencies beyond the Python standard library (numpy optional). The engine runs headless:
only physics + game logic are instantiated, so thousands of steps per second are possible.

    env = TurboEnv("../zig-out/bin")           # folder with libmacro_sim + libturbo_racers + assets/
    obs = env.reset(seed=1)
    obs, reward, done, info = env.step([throttle, steer, brake])

Observation (21 floats): 9 whiskers (0..1), speed, lateral offset, heading sin/cos, curvature at
10/40/80 m, speed-vs-guide error, distance to next corner, previous throttle & steer, on-grass.
"""
import ctypes, os, sys

OBS_SIZE, ACT_SIZE = 21, 3

class _Config(ctypes.Structure):
    _fields_ = [("game_directory", ctypes.c_char_p), ("game_module", ctypes.c_char_p),
                ("seed", ctypes.c_uint64), ("fixed_hz", ctypes.c_float)]

def _lib_name(base):
    if sys.platform.startswith("win"):
        return f"{base}.dll"
    if sys.platform == "darwin":
        return f"lib{base}.dylib"
    return f"lib{base}.so"

class TurboEnv:
    def __init__(self, game_dir, cars=6, laps=3, agent_cars=1, hz=60.0, frame_skip=4, seed=1):
        self.game_dir = os.path.abspath(game_dir)
        self.lib = ctypes.CDLL(os.path.join(self.game_dir, _lib_name("macro_sim")))
        L = self.lib
        L.macro_sim_create.restype = ctypes.c_void_p
        L.macro_sim_create.argtypes = [ctypes.POINTER(_Config)]
        L.macro_sim_destroy.argtypes = [ctypes.c_void_p]
        L.macro_sim_reset.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        L.macro_sim_step.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.macro_sim_step.restype = ctypes.c_int
        for fn in (L.macro_sim_read, L.macro_sim_write):
            fn.restype = ctypes.c_size_t
        L.macro_sim_read.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        L.macro_sim_write.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        L.macro_sim_time.restype = ctypes.c_double
        L.macro_sim_time.argtypes = [ctypes.c_void_p]

        self.agent_cars, self.frame_skip = agent_cars, frame_skip
        cfg = _Config(self.game_dir.encode(), b"turbo_racers", seed, hz)
        self.sim = L.macro_sim_create(ctypes.byref(cfg))
        if not self.sim:
            raise RuntimeError("macro_sim_create failed (is the game library next to macro_sim?)")
        self._write("game.config", [cars, laps, agent_cars, 0])
        self._obs = (ctypes.c_float * OBS_SIZE)()
        self._one = (ctypes.c_float * 1)()
        self._info = (ctypes.c_float * 4)()

    def _write(self, channel, values):
        arr = (ctypes.c_float * len(values))(*values)
        self.lib.macro_sim_write(self.sim, channel.encode(), arr, len(values))

    def _read_obs(self, car):
        self.lib.macro_sim_read(self.sim, f"car{car}.obs".encode(), self._obs, OBS_SIZE)
        return list(self._obs)

    def _read1(self, channel):
        self.lib.macro_sim_read(self.sim, channel.encode(), self._one, 1)
        return self._one[0]

    def reset(self, seed=1):
        self.lib.macro_sim_reset(self.sim, seed)
        self.lib.macro_sim_step(self.sim, 1)  # populate channels
        return [self._read_obs(i) for i in range(self.agent_cars)] if self.agent_cars > 1 else self._read_obs(0)

    def step(self, actions):
        acts = actions if self.agent_cars > 1 else [actions]
        for i, a in enumerate(acts):
            self._write(f"car{i}.action", list(a) + [0.0] * (ACT_SIZE - len(a)))
        reward = [0.0] * self.agent_cars
        for _ in range(self.frame_skip):
            self.lib.macro_sim_step(self.sim, 1)
            for i in range(self.agent_cars):
                reward[i] += self._read1(f"car{i}.reward")
        obs = [self._read_obs(i) for i in range(self.agent_cars)]
        done = [self._read1(f"car{i}.done") > 0.5 for i in range(self.agent_cars)]
        self.lib.macro_sim_read(self.sim, b"race.info", self._info, 4)
        info = {"race_time": self._info[0], "phase": int(self._info[1]), "track_length": self._info[2]}
        if self.agent_cars == 1:
            return obs[0], reward[0], done[0], info
        return obs, reward, done, info

    def expert(self, car=0):
        """Action the built-in steering-behaviour AI would take for agent car `car` (imitation target)."""
        buf = (ctypes.c_float * ACT_SIZE)()
        self.lib.macro_sim_read(self.sim, f"car{car}.expert".encode(), buf, ACT_SIZE)
        return list(buf)

    def telemetry(self, cars):
        """Per-car [raceDistance, speed, lateral, place, lap, onGrass, ...] (14 floats per car)."""
        buf = (ctypes.c_float * (cars * 14))()
        self.lib.macro_sim_read(self.sim, b"cars.state", buf, cars * 14)
        return [list(buf[i * 14:(i + 1) * 14]) for i in range(cars)]

    def close(self):
        if self.sim:
            self.lib.macro_sim_destroy(self.sim)
            self.sim = None

    def __del__(self):
        self.close()

def heuristic_policy(obs):
    """Hand-written baseline: steer back to the centre line and towards open space, slow before corners."""
    whiskers = obs[0:9]
    lateral, heading_sin, curvature, guide_err = obs[10], obs[11], obs[14], obs[16]
    steer = 1.2 * heading_sin + 0.5 * lateral - 1.5 * curvature + 0.6 * (whiskers[2] - whiskers[6])
    throttle = 1.0 if guide_err > 0.02 else 0.3
    brake = min(1.0, -guide_err * 6.0) if guide_err < -0.05 else 0.0
    return [throttle, max(-1.0, min(1.0, steer)), brake]

if __name__ == "__main__":
    import time
    env = TurboEnv(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "zig-out", "bin"))
    obs = env.reset(seed=42)
    total, steps, start = 0.0, 0, time.time()
    while True:
        obs, r, done, info = env.step(heuristic_policy(obs))
        total += r
        steps += 1
        if done or steps >= 3000:
            break
    dt = time.time() - start
    print(f"steps={steps} sim_time={info['race_time']:.1f}s reward={total:.2f} track={info['track_length']:.0f}m "
          f"speed={steps * env.frame_skip / dt:.0f} sim-steps/s")
