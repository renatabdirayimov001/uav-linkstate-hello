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
    # stage 10 options; defaults reproduce stages 3-9
    vel_source: str = "doppler"              # "doppler": sigma_vr = vr_sigma; "fd": 2 sigma / 1 s
    vr_sigma: float = 0.5                    # radial-speed error of GNSS Doppler velocity (m/s)
    tc_header_bytes: int = 16                # TC message: header + 8 bytes per advertised link
    req_bytes: int = 1                       # requested-interval field per neighbour entry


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
        self.rx_long = {}                              # (rx, tx) -> last 64 outcomes (DAT metric)
        self.next_hello = self.rng.uniform(0, 1.0, self.N)
        self.sources = self.rng.choice(n, size=min(cfg.n_sources, n), replace=False)
        self.next_pkt = self.rng.uniform(0, 1.0 / cfg.status_rate, len(self.sources))
        self.view_up = np.zeros((self.N, self.N), bool)
        self.view_w = np.full((self.N, self.N), np.inf)
        self.dist_gs = np.full(self.N, np.inf)
        self.critical = {}
        self.next_tc = 0.0
        self._measuring = False
        self.m = dict(sent=0, delivered=0, delays=[], hello_bytes=0.0, hellos=0,
                      false_down=0.0, missed_down=0.0, link_time=0.0,
                      det_delays=[], outage=0.0, breaks=0, warned=0, nh_changes=0,
                      nh_checks=0)
        self.prev_nh = {}
        self.phys_down_since = {}
        self.last_ok = {s: None for s in self.sources}
        # stage 10: receiver-requested intervals, node-interval and state statistics
        self.known_req = {}                            # (sender, requester) -> (T, time)
        self.last_T = np.full(self.N, np.nan)
        self.m.update(tc_bytes=0.0, brk_already=0, brk_detected=0, brk_missed=0,
                      det_after=[], det_cens=[], t_sum=0.0, t_n=0, t_at_min=0, t_at_max=0,
                      t_changes=0, state_changes=0)
        sig = cfg.gps_sigma
        self.sig_vr = cfg.vr_sigma if cfg.vel_source == "doppler" else 2.0 * sig / 1.0
        # noise-aware LET bound: distance error sqrt(2) sigma (two GNSS receivers); radial
        # speed error = measurement error (+) manoeuvre term sigma_man (calibrated, stage 10)
        sig_man = method.get("sigma_man", 0.0)
        self.noise = (np.sqrt(2.0) * sig, float(np.hypot(self.sig_vr, sig_man)))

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
        if self.method.get("metric") == "dat":
            # RFC 7779 DAT (single data rate): directional cost 1 / p, with p the HELLO
            # delivery ratio over the last DAT_MEMORY_LENGTH = 64 expected HELLOs
            h = self.rx_long.get((rx, tx))
            pdr = np.mean(h) if h else 0.0
            w = 1.0 / max(pdr, 0.05)
        else:
            h = self.rx_hist.get((rx, tx))
            pdr = np.mean(h) if h else 0.0
            w = 1.0 / max(pdr, 0.05) ** 2                # ETX with symmetric-link assumption
        st = self.est[(rx, tx)].state
        if self.method.get("proactive"):
            if st == DEGRADING:
                w *= self.method.get("degrading_penalty", 3.0)
            elif st == RECOVERING:
                w *= self.method.get("recovering_penalty", 10.0)
        return w

    # ------------------------------------------------------------------ HELLO
    def send_hello(self, i, t, snr, d, pos, vel):
        cfg, meth = self.cfg, self.method
        request = meth.get("interval_mode", "own") == "request"
        nb = sum(1 for (rx, tx) in self.est if rx == i and self.believed_up(rx, tx))
        per_nb = cfg.per_neighbour_bytes + (cfg.req_bytes if request else 0)
        self.m["hello_bytes"] += cfg.hello_bytes + per_nb * nb
        self.m["hellos"] += 1
        measuring = t >= cfg.warmup
        # interval each incoming link (i <- tx) needs, from i's own estimate; carried in this
        # HELLO as a per-neighbour request when interval_mode == "request"
        own = {tx: e.next_interval() for (rx, tx), e in self.est.items() if rx == i}
        inst = snr[i] + self.ch.rician_gain_db(self.N, self.ch.k_row(i))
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
                self.rx_long[key] = []
            rel = pos[i] - pos[j]
            dv = vel[i] - vel[j]
            dist = d[i, j] + self.mrng.normal(0, cfg.gps_sigma * np.sqrt(2))
            vr = float(rel @ dv) / max(d[i, j], 1.0) + self.mrng.normal(0, self.sig_vr)
            if t_blk is not None:
                self.est[key].ext_lifetime = float(t_blk[j])
            e = self.est[key]
            if meth.get("noise_aware") and hasattr(e, "noise"):
                e.noise = self.noise
            st0 = e.state
            e.step(t, bool(ok[j]), float(inst[j]) if ok[j] else None, dist, vr)
            if measuring and e.state != st0:
                self.m["state_changes"] += 1
            if request and ok[j] and j in own:
                self.known_req[(j, i)] = (own[j], t)     # i asks j to send at least every own[j]
            h = self.rx_hist[key]
            h.append(1.0 if ok[j] else 0.0)
            if len(h) > 8:
                h.pop(0)
            if meth.get("metric") == "dat":
                hl = self.rx_long[key]
                hl.append(1.0 if ok[j] else 0.0)
                if len(hl) > 64:
                    hl.pop(0)
        # HELLO interval: the node serves its route-critical links (current and backup next
        # hops, and neighbours that forward through it); other links use the median.
        #   interval_mode "own"     : from i's estimates of its incoming links (stages 4-9)
        #   interval_mode "request" : from the intervals its neighbours requested for the
        #                             links they receive from i (stale requests expire)
        if request:
            t_max = meth.get("t_max_req", 3.0)
            src = {v: T_ for (snd, v), (T_, ts) in self.known_req.items()
                   if snd == i and t - ts <= 3 * t_max}
        else:
            src = own
        rule = meth.get("node_rule", "critical")
        crit = [src[v] for v in self.critical.get(i, ()) if v in src]
        if rule == "min_all" and src:
            T = min(src.values())
        elif rule == "critical" and crit:
            T = min(crit)
        elif src:
            T = float(np.median(list(src.values())))
        else:
            T = meth.get("t_default", 1.0)
        vref = meth.get("tmax_vref")                  # speed-dependent cap on the interval
        if vref:
            sp = float(np.linalg.norm(vel[i]))
            T = min(T, max(meth.get("t_min", 1.0), 3.0 * min(1.0, vref / max(sp, 1e-6))))
        if measuring and i != self.gs and meth.get("adaptive_stats"):
            self.m["t_sum"] += T
            self.m["t_n"] += 1
            self.m["t_at_min"] += int(T <= meth.get("t_min", 1.0) + 1e-6)
            self.m["t_at_max"] += int(T >= 3.0 - 1e-6)
            if np.isfinite(self.last_T[i]) and abs(T - self.last_T[i]) > 1e-6:
                self.m["t_changes"] += 1
        self.last_T[i] = T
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
        if self._measuring:
            # each node originates one TC listing its usable links (flooding not counted)
            self.m["tc_bytes"] += self.cfg.tc_header_bytes * self.N + 8 * int(up.sum())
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
                    p = self.ch.success_prob(snr[u, v] + self.ch.rician_gain_db(1, self.ch.k_pair(u, v))[0])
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
            # break = mean SNR more than 3 dB below gamma50; it ends when the mean SNR is back
            # above gamma50. Outcomes: already down at onset / detected after onset / missed.
            if s < th - 3:
                if key not in self.phys_down_since:
                    self.phys_down_since[key] = (t, False)
                    self.m["breaks"] += 1                # early warning: flagged at break onset
                    self.m["warned"] += int(e.state != STABLE)
                    if not up:
                        self.m["brk_already"] += 1
                        self.m["det_cens"].append(0.0)
                t0, done = self.phys_down_since[key]
                if not done and not up:
                    self.m["det_delays"].append(t - t0)
                    self.phys_down_since[key] = (t0, True)
                    if t > t0:
                        self.m["brk_detected"] += 1
                        self.m["det_after"].append(t - t0)
                        self.m["det_cens"].append(t - t0)
            elif s > th:
                if key in self.phys_down_since:
                    t0, done = self.phys_down_since.pop(key)
                    if not done:
                        self.m["brk_missed"] += 1
                        self.m["det_cens"].append(t - t0)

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
            self._measuring = t >= cfg.warmup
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
            # stage 10 metrics
            "tc_Bps_per_node": m["tc_bytes"] / T / self.N,
            "control_Bps_per_node": m["hello_bytes"] / self.cfg.duration / self.N
                                    + m["tc_bytes"] / T / self.N,
            "brk_already_%": 100 * m["brk_already"] / max(m["breaks"], 1),
            "brk_detected_%": 100 * m["brk_detected"] / max(m["breaks"], 1),
            "brk_missed_%": 100 * m["brk_missed"] / max(m["breaks"], 1),
            "detect_after_onset_s": float(np.mean(m["det_after"])) if m["det_after"] else np.nan,
            "detect_censored_s": float(np.mean(m["det_cens"])) if m["det_cens"] else np.nan,
            "T_mean_s": m["t_sum"] / m["t_n"] if m["t_n"] else np.nan,
            "T_at_min_%": 100 * m["t_at_min"] / m["t_n"] if m["t_n"] else np.nan,
            "T_at_max_%": 100 * m["t_at_max"] / m["t_n"] if m["t_n"] else np.nan,
            "T_changes_per_node_min": 60 * m["t_changes"] / (T * self.cfg.n_uav),
            "state_changes_per_link_min": 60 * m["state_changes"] / max(m["link_time"], 1e-9),
        }
