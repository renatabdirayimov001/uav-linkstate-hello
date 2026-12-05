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


class GroupMobility:
    """Reference Point Group Mobility (Hong et al., 1999): UAVs fly in groups of `group`;
    each group's reference point follows the 3D Gauss-Markov model and every member keeps a
    slowly wandering offset (radius `radius` m) from it, as in formation or team search."""

    def __init__(self, n, area, speed, rng, h_range=(50.0, 120.0), group=5, radius=150.0,
                 wander=1.5):
        self.n, self.area, self.rng, self.h_range = n, area, rng, h_range
        self.n_groups = int(np.ceil(n / group))
        self.ref = GaussMarkov3D(self.n_groups, area, speed, rng, h_range=h_range)
        self.gid = np.arange(n) // group
        ang = rng.uniform(0, 2 * np.pi, n)
        rad = radius * np.sqrt(rng.uniform(0.05, 1.0, n))
        self.off = np.c_[rad * np.cos(ang), rad * np.sin(ang)]
        self.radius, self.wander = radius, wander
        self.dh = rng.uniform(-15, 15, n)
        self.xy = np.clip(self.ref.xy[self.gid] + self.off, 0, area)
        self.h = np.clip(self.ref.h[self.gid] + self.dh, *h_range)

    def step(self, dt):
        self.ref.step(dt)
        dv = self.wander * self.rng.normal(size=(self.n, 2))
        new_off = self.off + dv * dt
        r = np.linalg.norm(new_off, axis=1, keepdims=True)
        new_off = np.where(r > self.radius, new_off * self.radius / np.maximum(r, 1e-9), new_off)
        xy = np.clip(self.ref.xy[self.gid] + new_off, 0, self.area)
        h = np.clip(self.ref.h[self.gid] + self.dh, *self.h_range)
        v = np.c_[(xy - self.xy) / dt, (h - self.h) / dt]
        self.off, self.xy, self.h = new_off, xy, h
        return v


MODELS = {"gauss_markov": GaussMarkov3D, "rwp": RandomWaypoint, "zigzag": ZigzagSearch,
          "group": GroupMobility}
