"""Discrete-time FANET simulator: HELLO-based neighbour sensing, link-state routing
with periodic topology snapshots (OLSR-like TC dissemination), local next-hop choice,
MAC retries and periodic status traffic towards a ground station.

All methods share the same mobility, channel, traffic and ETX metric for a given seed;
only the link estimator (and its HELLO interval) differs.
"""
import heapq
from dataclasses import dataclass, field

import numpy as np

from estimator.link_state import BROKEN, DEGRADING, RECOVERING, STABLE
from sim.channel import Channel, TerrainMap
from sim.mobility import MODELS

UP_STATES = (STABLE, DEGRADING)


@dataclass
class SimConfig:
    n_uav: int = 10
    speed: float = 10.0
    mobility: str = "gauss_markov"
    area: float = 3000.0
    duration: float = 300.0
    dt: float = 0.1
    terrain_path: str | None = None          # None = flat terrain
    h_range: tuple = (50.0, 120.0)
    tc_interval: float = 2.0                 # topology snapshot period (s)
    status_rate: float = 1.0                 # packets/s per source
    n_sources: int = 4
    mac_retries: int = 4
    hello_bytes: int = 24
    per_neighbour_bytes: int = 8
    gps_sigma: float = 3.0
    warmup: float = 20.0
    channel: dict = field(default_factory=dict)


class Simulator:
    def __init__(self, cfg: SimConfig, method, seed: int):
        self.cfg, self.method = cfg, method
        self.rng = np.random.default_rng(seed)        # shared physical randomness
        self.mrng = np.random.default_rng(seed + 10_000)
        n = cfg.n_uav
        self.N = n + 1                                 # last node = ground station
        self.gs = n
        self.mob = MODELS[cfg.mobility](n, cfg.area, cfg.speed, self.rng, h_range=cfg.h_range)
        self.terrain = TerrainMap(cfg.terrain_path, cfg.area) if cfg.terrain_path else None
        self.ch = Channel(self.N, self.rng, terrain=self.terrain, **cfg.channel)
        self.gs_xy = np.array([cfg.area / 2, cfg.area / 2])
        self.r_eff = 10 ** ((self.ch.ptx - self.ch.noise - self.ch.snr50 - self.ch.pl0) / (10 * self.ch.n))
        self.est = {}                                  # (rx, tx) -> estimator
        self.rx_hist = {}                              # (rx, tx) -> last 8 HELLO outcomes (ETX)
        self.next_hello = self.rng.uniform(0, 1.0, self.N)
        self.sources = self.rng.choice(n, size=min(cfg.n_sources, n), replace=False)
        self.next_pkt = self.rng.uniform(0, 1.0 / cfg.status_rate, len(self.sources))
        self.view_up = np.zeros((self.N, self.N), bool)
        self.view_w = np.full((self.N, self.N), np.inf)
        self.dist_gs = np.full(self.N, np.inf)
        self.critical = {}
        self.next_tc = 0.0
        self.m = dict(sent=0, delivered=0, delays=[], hello_bytes=0.0, hellos=0,
                      false_down=0.0, missed_down=0.0, link_time=0.0,
                      det_delays=[], outage=0.0, breaks=0, warned=0, nh_changes=0,
                      nh_checks=0)
        self.prev_nh = {}
        self.phys_down_since = {}
        self.last_ok = {s: None for s in self.sources}

    # ------------------------------------------------------------------ helpers
    def positions(self):
        xy = np.vstack([self.mob.xy, self.gs_xy])
        h = np.r_[self.mob.h, 2.0]
        ground = self.terrain.height(xy[:, 0], xy[:, 1]) if self.terrain else np.zeros(self.N)
        return np.c_[xy, ground + h]

    def believed_up(self, rx, tx):
        """Usable for forwarding. Proactive methods keep Recovering links as a last resort
        (high cost) instead of discarding them."""
        e = self.est.get((rx, tx))
        if e is None:
            return False
        if e.state in UP_STATES:
            return True
        return bool(self.method.get("proactive")) and e.state == RECOVERING

    def etx_weight(self, rx, tx):
        h = self.rx_hist.get((rx, tx))
        pdr = np.mean(h) if h else 0.0
        w = 1.0 / max(pdr, 0.05) ** 2                    # ETX with symmetric-link assumption
        st = self.est[(rx, tx)].state
        if self.method.get("proactive"):
            if st == DEGRADING:
                w *= self.method.get("degrading_penalty", 3.0)
            elif st == RECOVERING:
                w *= self.method.get("recovering_penalty", 10.0)
        return w

    # ------------------------------------------------------------------ HELLO
    def send_hello(self, i, t, snr, d, pos, vel):
        cfg = self.cfg
        nb = sum(1 for (rx, tx) in self.est if rx == i and self.believed_up(rx, tx))
        self.m["hello_bytes"] += cfg.hello_bytes + cfg.per_neighbour_bytes * nb
        self.m["hellos"] += 1
        inst = snr[i] + self.ch.rician_gain_db(self.N)
        t_blk = None
        if self.method.get("terrain_aware") and self.terrain is not None:
            noisy = pos + self.mrng.normal(0, cfg.gps_sigma, pos.shape)
            others = np.arange(self.N)
            t_blk = self.ch.predict_block_time(noisy[i], vel[i], noisy[others], vel[others])
        ok = self.rng.random(self.N) < self.ch.success_prob(inst)
        for j in range(self.N):
            if j == i:
                continue
            key = (j, i)
            if key not in self.est:
                if not ok[j]:
                    continue
                self.est[key] = self.method["factory"](self.ch.snr50, self.r_eff)
                self.rx_hist[key] = []
            rel = pos[i] - pos[j]
            dv = vel[i] - vel[j]
            dist = d[i, j] + self.mrng.normal(0, cfg.gps_sigma * np.sqrt(2))
            vr = float(rel @ dv) / max(d[i, j], 1.0) + self.mrng.normal(0, 0.5)
            if t_blk is not None:
                self.est[key].ext_lifetime = float(t_blk[j])
            self.est[key].step(t, bool(ok[j]), float(inst[j]) if ok[j] else None, dist, vr)
            h = self.rx_hist[key]
            h.append(1.0 if ok[j] else 0.0)
            if len(h) > 8:
                h.pop(0)
        # HELLO interval: the node serves its route-critical links (current and backup next
        # hops, and neighbours that forward through it); other links use the median.
        own = {tx: e.next_interval() for (rx, tx), e in self.est.items() if rx == i}
        crit = [own[v] for v in self.critical.get(i, ()) if v in own]
        if crit:
            T = min(crit)
        elif own:
            T = float(np.median(list(own.values())))
        else:
            T = self.method.get("t_default", 1.0)
        self.next_hello[i] = t + T * self.rng.uniform(0.9, 1.1)

    # ------------------------------------------------------------------ routing
    def topology_snapshot(self):
        up = np.zeros((self.N, self.N), bool)
        w = np.full((self.N, self.N), np.inf)
        for (rx, tx), e in self.est.items():
            if self.believed_up(rx, tx):
                up[rx, tx] = True                       # rx can forward to tx
                w[rx, tx] = self.etx_weight(rx, tx)
        self.view_up, self.view_w = up, w
        # Dijkstra towards the ground station on the snapshot
        dist = np.full(self.N, np.inf)
        dist[self.gs] = 0.0
        pq = [(0.0, self.gs)]
        while pq:
            dd, v = heapq.heappop(pq)
            if dd > dist[v]:
                continue
            for u in np.where(up[:, v])[0]:
                nd = dd + w[u, v]
                if nd < dist[u]:
                    dist[u] = nd
                    heapq.heappush(pq, (nd, u))
        self.dist_gs = dist
        self.critical = {u: set() for u in range(self.N)}
        for s_ in self.sources:                       # route churn of the traffic sources
            nh = self.next_hops(s_, {s_})[:1]
            nh = nh[0] if nh else None
            if s_ in self.prev_nh:
                self.m["nh_checks"] += 1
                self.m["nh_changes"] += int(nh != self.prev_nh[s_])
            self.prev_nh[s_] = nh
        for u in range(self.N):
            if u == self.gs:
                continue
            for v in self.next_hops(u, {u})[:2]:
                self.critical[u].add(v)
                self.critical[v].add(u)

    def next_hops(self, u, visited):
        """Candidate next hops ranked by live local belief + snapshot cost-to-go."""
        cands = []
        for v in range(self.N):
            if v == u or v in visited or not self.believed_up(u, v):
                continue
            cost = self.etx_weight(u, v) + (0.0 if v == self.gs else self.dist_gs[v])
            if np.isfinite(cost):
                cands.append((cost, v))
        return [v for _, v in sorted(cands)]

    def forward(self, src, snr):
        hop_delay, u, visited, t_total = 0.001, src, {src}, 0.0
        for _ in range(15):
            if u == self.gs:
                return True, t_total
            delivered = False
            for v in self.next_hops(u, visited)[:2]:     # best next hop, then one local detour
                for _attempt in range(self.cfg.mac_retries):
                    t_total += 0.002
                    p = self.ch.success_prob(snr[u, v] + self.ch.rician_gain_db(1)[0])
                    if self.rng.random() < p:
                        delivered = True
                        break
                if delivered:
                    t_total += hop_delay
                    visited.add(v)
                    u = v
                    break
            if not delivered:
                return False, t_total
        return u == self.gs, t_total

    # ------------------------------------------------------------------ metrics
    def link_metrics(self, t, snr):
        dt, th = self.cfg.dt, self.ch.snr50
        for (rx, tx), e in self.est.items():
            s = snr[rx, tx]
            up = self.believed_up(rx, tx)          # usable for forwarding
            self.m["link_time"] += dt
            if not up and s > th + 3:
                self.m["false_down"] += dt
            if up and s < th - 3:
                self.m["missed_down"] += dt
            key = (rx, tx)
            if s < th - 3:
                if key not in self.phys_down_since:
                    self.phys_down_since[key] = (t, False)
                    self.m["breaks"] += 1                # early warning: flagged at break onset
                    self.m["warned"] += int(e.state != STABLE)
                t0, done = self.phys_down_since[key]
                if not done and not up:
                    self.m["det_delays"].append(t - t0)
                    self.phys_down_since[key] = (t0, True)
            elif s > th:
                self.phys_down_since.pop(key, None)

    # ------------------------------------------------------------------ main loop
    def run(self):
        cfg = self.cfg
        pos = self.positions()
        vel = np.zeros((self.N, 3))
        self.ch.update_terrain(pos)
        t, next_terrain = 0.0, 1.0
        while t < cfg.duration:
            v_uav = self.mob.step(cfg.dt)
            prev = pos
            pos = self.positions()
            vel = np.vstack([v_uav, np.zeros(3)])
            self.ch.update_shadowing(pos, prev)
            if t >= next_terrain:
                self.ch.update_terrain(pos)
                next_terrain += 1.0
            snr, d = self.ch.mean_snr(pos)
            for i in np.where(self.next_hello <= t)[0]:
                self.send_hello(i, t, snr, d, pos, vel)
            if t >= self.next_tc:
                self.topology_snapshot()
                self.next_tc += cfg.tc_interval
            measuring = t >= cfg.warmup
            for k, s in enumerate(self.sources):
                if self.next_pkt[k] <= t:
                    self.next_pkt[k] += 1.0 / cfg.status_rate
                    ok, delay = self.forward(s, snr)
                    if measuring:
                        self.m["sent"] += 1
                        if ok:
                            self.m["delivered"] += 1
                            self.m["delays"].append(delay)
                            if self.last_ok[s] is not None and t - self.last_ok[s] > 2.0:
                                self.m["outage"] += t - self.last_ok[s]
                            self.last_ok[s] = t
                    elif ok:
                        self.last_ok[s] = t
            if measuring:
                self.link_metrics(t, snr)
            t += cfg.dt
        return self.summary()

    def summary(self):
        m, T = self.m, self.cfg.duration - self.cfg.warmup
        delays = np.array(m["delays"]) * 1000
        return {
            "pdr": m["delivered"] / max(m["sent"], 1),
            "delay_mean_ms": float(delays.mean()) if len(delays) else np.nan,
            "delay_p95_ms": float(np.percentile(delays, 95)) if len(delays) else np.nan,
            "hello_Bps_per_node": m["hello_bytes"] / self.cfg.duration / self.N,
            "hellos_per_s_per_node": m["hellos"] / self.cfg.duration / self.N,
            "false_down_%": 100 * m["false_down"] / max(m["link_time"], 1e-9),
            "missed_down_%": 100 * m["missed_down"] / max(m["link_time"], 1e-9),
            "detect_delay_s": float(np.mean(m["det_delays"])) if m["det_delays"] else np.nan,
            "outage_%": 100 * m["outage"] / (T * len(self.sources)),
            "early_warning_%": 100 * m["warned"] / max(m["breaks"], 1),
            "route_change_%": 100 * m["nh_changes"] / max(m["nh_checks"], 1),
        }
