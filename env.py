"""Top-down racing environment with limited tyre grip (the car can drift)."""
import json
import numpy as np
import gymnasium as gym

N, DT, MAX_SPEED = 300, 0.1, 30.0
RAYS = np.radians([-90, -60, -40, -20, -8, 0, 8, 20, 40, 60, 90])


def random_track(seed):
    """Return a closed track as {'width', 'points'} in metres."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(8, 14))
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    radii = rng.uniform(65, 135, n)
    return {"width": float(rng.uniform(11, 15)),
            "points": np.c_[radii * np.cos(angles), radii * np.sin(angles)].round(1).tolist()}


def spline(points):
    """Catmull-Rom loop, resampled to N evenly spaced points."""
    p = np.asarray(points, float)
    t = np.linspace(0, 1, 50, endpoint=False)[:, None]
    dense = []
    for i in range(len(p)):
        a, b, c, d = (p[(i + k) % len(p)] for k in (-1, 0, 1, 2))
        dense.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2
                            + (3 * b - a - 3 * c + d) * t**3))
    dense = np.vstack(dense + [p[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    u = np.linspace(0, s[-1], N, endpoint=False)
    return np.c_[np.interp(u, s, dense[:, 0]), np.interp(u, s, dense[:, 1])], s[-1]


class RacingEnv(gym.Env):
    def __init__(self, track=None, max_steps=1500):
        self.fixed = json.load(open(track)) if isinstance(track, str) else track
        self.max_steps = max_steps
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)  # steer, throttle/brake
        self.observation_space = gym.spaces.Box(-5, 5, (len(RAYS) + 6,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # Training seeds start at 1000; seeds below that are reserved for testing.
        track = self.fixed or random_track(int(self.np_random.integers(1000, 10**9)))
        self.half = track["width"] / 2
        self.line, self.length = spline(track["points"])
        tangent = np.roll(self.line, -1, 0) - np.roll(self.line, 1, 0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        normal = np.c_[-tangent[:, 1], tangent[:, 0]]
        self.dirs = np.arctan2(tangent[:, 1], tangent[:, 0])
        edges = [self.line + normal * self.half, self.line - normal * self.half]
        self.wall_a = np.vstack(edges)
        self.wall_d = np.vstack([np.roll(e, -1, 0) - e for e in edges])
        self.pos = self.line[0].copy()
        self.heading = self.dirs[0]
        self.vel = np.zeros(2)
        self.idx = self.progress = self.steps = 0
        return self._obs(), {}

    def _lidar(self):
        ang = self.heading + RAYS
        r = np.c_[np.cos(ang), np.sin(ang)][:, None, :]
        q = self.wall_a - self.pos
        d = self.wall_d
        den = r[..., 0] * d[:, 1] - r[..., 1] * d[:, 0]
        den = np.where(np.abs(den) < 1e-9, 1e-9, den)
        t = (q[:, 0] * d[:, 1] - q[:, 1] * d[:, 0]) / den
        u = (q[:, 0] * r[..., 1] - q[:, 1] * r[..., 0]) / den
        return np.where((t >= 0) & (u >= 0) & (u <= 1), t, 80.0).min(1).clip(0, 80)

    def _obs(self):
        fwd = np.array([np.cos(self.heading), np.sin(self.heading)])
        side = np.array([-fwd[1], fwd[0]])
        look = self.dirs[(self.idx + np.array([3, 10, 20, 35])) % N] - self.heading
        look = np.arctan2(np.sin(look), np.cos(look))
        return np.r_[self._lidar() / 40, self.vel @ fwd / MAX_SPEED,
                     self.vel @ side / 10, look].astype(np.float32)

    def step(self, action):
        steer, pedal = np.clip(action, -1, 1)
        fwd = np.array([np.cos(self.heading), np.sin(self.heading)])
        speed = self.vel @ fwd
        self.heading += steer * 1.8 * min(1.0, abs(speed) / 8) * DT
        fwd = np.array([np.cos(self.heading), np.sin(self.heading)])
        side = np.array([-fwd[1], fwd[0]])
        long_v, lat_v = self.vel @ fwd, self.vel @ side
        long_v += pedal * (9 if pedal > 0 else 18) * DT
        long_v = np.clip(long_v - 0.005 * long_v * abs(long_v) * DT, 0, MAX_SPEED)
        lat_v -= np.clip(lat_v, -18 * DT, 18 * DT)  # grip limit: excess becomes drift
        self.vel = fwd * long_v + side * lat_v
        self.pos += self.vel * DT
        self.steps += 1

        near = (self.idx + np.arange(-10, 11)) % N
        dist = np.linalg.norm(self.line[near] - self.pos, axis=1)
        new = int(near[dist.argmin()])
        delta = (new - self.idx + N // 2) % N - N // 2
        self.idx = new
        self.progress += delta
        off = dist.min() > self.half
        lap = self.progress >= N
        reward = 0.1 * delta * self.length / N - 0.02 - 10 * off + 20 * lap
        info = {"lap": bool(lap), "progress": min(self.progress / N, 1.0), "time": self.steps * DT}
        return self._obs(), float(reward), bool(off or lap), self.steps >= self.max_steps, info
