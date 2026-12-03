"""UAV mobility models in a square area; altitude is kept above ground level (AGL)."""
import numpy as np


class GaussMarkov3D:
    def __init__(self, n, area, speed, rng, alpha=0.85, h_range=(50.0, 120.0)):
        self.n, self.area, self.rng, self.alpha = n, area, rng, alpha
        self.mean_speed, self.h_range = speed, h_range
        self.xy = rng.uniform(0.2 * area, 0.8 * area, (n, 2))
        self.h = rng.uniform(*h_range, n)
        self.speed = np.full(n, speed)
        self.heading = rng.uniform(0, 2 * np.pi, n)
        self.vz = np.zeros(n)

    def step(self, dt):
        a, r = self.alpha, self.rng
        s = np.sqrt(1 - a ** 2)
        self.speed = a * self.speed + (1 - a) * self.mean_speed + s * 0.3 * self.mean_speed * r.normal(size=self.n)
        self.speed = np.clip(self.speed, 0.2 * self.mean_speed, 1.8 * self.mean_speed)
        # steer back towards the centre near the border
        to_c = np.arctan2(self.area / 2 - self.xy[:, 1], self.area / 2 - self.xy[:, 0])
        edge = (self.xy < 0.1 * self.area).any(1) | (self.xy > 0.9 * self.area).any(1)
        mean_head = np.where(edge, to_c, self.heading)
        self.heading = a * self.heading + (1 - a) * mean_head + s * 0.4 * r.normal(size=self.n)
        self.vz = a * self.vz + s * 0.5 * r.normal(size=self.n)
        v = np.c_[np.cos(self.heading), np.sin(self.heading)] * self.speed[:, None]
        self.xy = np.clip(self.xy + v * dt, 0, self.area)
        self.h = np.clip(self.h + self.vz * dt, *self.h_range)
        return np.c_[v, self.vz]


class RandomWaypoint:
    def __init__(self, n, area, speed, rng, h_range=(50.0, 120.0), pause=2.0):
        self.n, self.area, self.rng, self.speed, self.pause = n, area, rng, speed, pause
        self.h_range = h_range
        self.xy = rng.uniform(0, area, (n, 2))
        self.h = rng.uniform(*h_range, n)
        self.target = rng.uniform(0, area, (n, 2))
        self.wait = np.zeros(n)

    def step(self, dt):
        d = self.target - self.xy
        dist = np.linalg.norm(d, axis=1)
        arrived = dist < self.speed * dt
        self.wait = np.where(arrived & (self.wait <= 0), self.pause, self.wait - dt)
        new = arrived & (self.wait <= dt)
        self.target[new] = self.rng.uniform(0, self.area, (new.sum(), 2))
        moving = (self.wait <= 0)[:, None]
        v = np.where(moving, d / np.maximum(dist, 1e-9)[:, None] * self.speed, 0.0)
        self.xy = self.xy + v * dt
        return np.c_[v, np.zeros(self.n)]


class ZigzagSearch:
    """Each UAV sweeps its own strip of the area (lawn-mower pattern), as in search missions."""

    def __init__(self, n, area, speed, rng, h_range=(50.0, 120.0), lane=150.0):
        self.n, self.area, self.speed, self.rng = n, area, speed, rng
        self.h_range = h_range
        strip = area / n
        self.x0 = np.arange(n) * strip
        self.strip, self.lane = strip, lane
        self.xy = np.c_[self.x0 + rng.uniform(0, strip, n), rng.uniform(0, area, n)]
        self.h = rng.uniform(*h_range, n)
        self.dir = rng.choice([-1.0, 1.0], n)

    def step(self, dt):
        v = np.zeros((self.n, 2))
        v[:, 1] = self.dir * self.speed
        new_y = self.xy[:, 1] + v[:, 1] * dt
        turn = (new_y < 0) | (new_y > self.area)
        self.dir[turn] *= -1
        shift = np.where(turn, self.lane, 0.0)
        x = self.xy[:, 0] + shift
        x = np.where(x > self.x0 + self.strip, self.x0, x)
        self.xy = np.c_[x, np.clip(new_y, 0, self.area)]
        return np.c_[v, np.zeros(self.n)]


MODELS = {"gauss_markov": GaussMarkov3D, "rwp": RandomWaypoint, "zigzag": ZigzagSearch}
