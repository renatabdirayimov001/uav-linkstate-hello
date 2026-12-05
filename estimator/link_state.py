"""Link-state estimators driven by HELLO receptions.

Every estimator receives one call per HELLO slot:
    step(t, received, rss, dist, v_radial) -> state
and exposes `next_interval()` (seconds until the next HELLO).

States: STABLE, DEGRADING, BROKEN, RECOVERING.
Reference estimators only use STABLE/BROKEN (or a warning flag mapped to DEGRADING).
"""
from collections import deque

import numpy as np

STABLE, DEGRADING, BROKEN, RECOVERING = "Stable", "Degrading", "Broken", "Recovering"
Z_EPS = 1.645          # one-sided z for epsilon = 0.05


def let_lower_bound(dist, v_radial, r_eff, gps_sigma=3.0, dt_vel=1.0):
    """Kinematic residual link lifetime and its lower confidence bound (s).

    LET = (R_eff - d) / v_r for an opening link (v_r > 0), inf otherwise.
    Position noise sigma propagates to d (sigma) and to v_r (sqrt(2) sigma / dt).
    """
    if v_radial is None or not np.isfinite(v_radial) or v_radial <= 0.05:
        return np.inf, np.inf
    let = max(r_eff - dist, 0.0) / v_radial
    sig_v = np.sqrt(2.0) * gps_sigma / dt_vel
    sig_let = np.sqrt(gps_sigma ** 2 + (let * sig_v) ** 2) / v_radial
    return let, max(let - Z_EPS * sig_let, 0.0)


class FourStateEstimator:
    """Proposed estimator: channel observations + kinematic lifetime bound, with hysteresis.

    A missed-HELLO run is declared a break after k_deg misses when the link was already
    Degrading, but only after k_stable misses when it was Stable (likely a short fade).
    """

    def __init__(self, rss_th, r_eff, window=8, alpha=0.3, pdr_stable=0.6,
                 m_enter=6.0, m_exit=8.0, slope_th=-1.5, horizon=5.0,
                 k_stable=5, k_deg=3, k_mid=None, m_recover=3, fast_recover=True,
                 adaptive=False, slope_on_ewma=False, margin_span=None,
                 t_fixed=1.0, t_min=1.0, t_max=3.0, tau_sw=0.3, growth=1.5,
                 use=("pdr", "margin", "slope", "let"), tblk_mode="state"):
        self.p = dict(rss_th=rss_th, r_eff=r_eff, alpha=alpha, pdr_stable=pdr_stable,
                      m_enter=m_enter, m_exit=m_exit, slope_th=slope_th, horizon=horizon,
                      k_stable=k_stable, k_deg=k_deg, m_recover=m_recover,
                      k_mid=k_deg if k_mid is None else k_mid, fast_recover=fast_recover)
        self.adaptive, self.t_fixed = adaptive, t_fixed
        self.margin_span = margin_span          # optional channel-aware cap (dB above m_enter for t_max)
        self.slope_on_ewma = slope_on_ewma      # trend of the smoothed RSS (robust to fast fading)
        self.t_min, self.t_max, self.tau_sw, self.growth = t_min, t_max, tau_sw, growth
        self.hist = deque(maxlen=window)        # (t, received, rss)
        self.state, self.ewma, self.miss, self.good = STABLE, None, 0, 0
        self.l_low, self.t_cur = np.inf, t_fixed
        self.ext_lifetime = np.inf               # optional terrain-predicted time to blockage
        # ablation: inputs that drive the state machine; tblk_mode = "state" (t_blk acts on the
        # state and the interval) or "interval" (t_blk only shortens the HELLO interval)
        self.use, self.tblk_mode = set(use), tblk_mode

    def _slope(self):
        pts = [(t, r) for t, ok, r in self.hist if ok]
        if len(pts) < 3:
            return 0.0
        t, r = np.array(pts).T
        tc = t - t.mean()
        den = float(tc @ tc)
        return float(tc @ (r - r.mean()) / den) if den > 1e-9 else 0.0

    def step(self, t, received, rss, dist, v_radial):
        p = self.p
        if received:
            self.ewma = rss if self.ewma is None else p["alpha"] * rss + (1 - p["alpha"]) * self.ewma
        self.hist.append((t, received, self.ewma if (self.slope_on_ewma and received) else rss))
        if received:
            self.miss, self.good = 0, self.good + 1
        else:
            self.miss, self.good = self.miss + 1, 0

        pdr = np.mean([ok for _, ok, _ in self.hist])
        slope = self._slope()
        _, let_low = let_lower_bound(dist, v_radial, p["r_eff"])
        t_snr = np.inf
        if self.ewma is not None and slope < 0:
            t_snr = max(self.ewma - p["rss_th"], 0.0) / (-slope)
        t_blk = self.ext_lifetime
        self.l_low = min(let_low, t_snr, t_blk) if self.state != STABLE else min(let_low, t_blk)

        margin = (self.ewma - p["rss_th"]) if self.ewma is not None else -np.inf
        # inputs excluded by the ablation take neutral values in the state logic only
        if "pdr" not in self.use:
            pdr = 1.0
        if "margin" not in self.use:
            margin = np.inf
        if "slope" not in self.use:
            slope = 0.0
        if "let" not in self.use:
            let_low = np.inf
        if self.tblk_mode == "interval":
            t_blk = np.inf
        warn = (pdr < p["pdr_stable"] or margin < p["m_enter"]
                or slope < p["slope_th"] or let_low < p["horizon"] or t_blk < p["horizon"])
        healthy = (pdr >= p["pdr_stable"] and margin >= p["m_exit"]
                   and slope >= p["slope_th"] and let_low >= p["horizon"]
                   and t_blk >= p["horizon"])

        # break-confirmation threshold depends on how the link was behaving:
        # trending down / kinematically closing / weak margin -> few misses (likely break);
        # degraded but flat -> intermediate; stable -> many misses (likely short fade)
        trending = (slope < p["slope_th"] or let_low < p["horizon"] or margin < p["m_enter"]
                    or t_blk < p["horizon"])
        strong = received and rss is not None and (rss - p["rss_th"]) >= p["m_exit"]

        s = self.state
        if s in (STABLE, DEGRADING):
            if s == STABLE:
                k = p["k_stable"]
            else:
                k = p["k_deg"] if trending else p["k_mid"]
            if self.miss >= k:
                s = BROKEN
            elif s == STABLE and (warn or (self.adaptive and self.miss >= 1)):
                # with stretched HELLO intervals a single miss already costs seconds,
                # so it moves the link to Degrading (shorter interval, k_deg confirmation)
                s = DEGRADING
            elif s == DEGRADING and healthy:
                s = STABLE
        elif s == BROKEN:
            if received:
                s = STABLE if (p["fast_recover"] and strong and not trending) else RECOVERING
        elif s == RECOVERING:
            if self.miss >= p["k_deg"]:
                s = BROKEN
            elif p["fast_recover"] and strong:
                s = STABLE if healthy else DEGRADING
            elif self.good >= p["m_recover"]:
                s = STABLE if healthy else DEGRADING
        self.state = s
        return s

    def next_interval(self):
        if not self.adaptive:
            return self.t_fixed
        # a link normally passes through Degrading before it breaks, where k_deg misses
        # confirm the break; the interval is sized so that k_deg HELLOs fit in L_low
        k = self.p["k_deg"]
        if self.state == BROKEN:
            self.t_cur = self.t_min
        elif self.state == RECOVERING:
            self.t_cur = min(self.t_cur * self.growth, self.t_max)
        else:
            t_star = (self.l_low - self.tau_sw) / k if np.isfinite(self.l_low) else self.t_max
            # channel-aware cap: kinematics cannot foresee terrain blockage, so links with a
            # small SNR margin keep short intervals even when the kinematic lifetime is long
            t_cap = self.t_max
            if self.margin_span:
                margin = (self.ewma - self.p["rss_th"]) if self.ewma is not None else 0.0
                frac = np.clip((margin - self.p["m_enter"]) / self.margin_span, 0.0, 1.0)
                t_cap = self.t_min + (self.t_max - self.t_min) * frac
            self.t_cur = float(np.clip(min(t_star, t_cap), self.t_min, self.t_max))
        return self.t_cur


class TimeoutEstimator:
    """Standard neighbour sensing: link lost after k consecutive missed HELLOs."""

    def __init__(self, k=3, t_fixed=1.0):
        self.k, self.t_fixed, self.miss, self.state = k, t_fixed, 0, STABLE

    def step(self, t, received, rss, dist, v_radial):
        self.miss = 0 if received else self.miss + 1
        if self.miss >= self.k:
            self.state = BROKEN
        elif received:
            self.state = STABLE
        return self.state

    def next_interval(self):
        return self.t_fixed


class RssiThresholdEstimator(TimeoutEstimator):
    """Single RSSI threshold: warning below rss_th + margin, break after k misses
    (one miss is enough while in warning)."""

    def __init__(self, rss_th, margin=6.0, k=3, t_fixed=1.0):
        super().__init__(k, t_fixed)
        self.rss_th, self.margin, self.last = rss_th, margin, None

    def step(self, t, received, rss, dist, v_radial):
        self.miss = 0 if received else self.miss + 1
        if received:
            self.last = rss
        warn = self.last is not None and self.last < self.rss_th + self.margin
        if self.miss >= self.k or (warn and self.miss >= 1):
            self.state = BROKEN
        elif received:
            self.state = DEGRADING if warn else STABLE
        return self.state


class LetOnlyEstimator(TimeoutEstimator):
    """Kinematic only: warning when LET < horizon, break after k misses."""

    def __init__(self, r_eff, horizon=5.0, k=3, t_fixed=1.0):
        super().__init__(k, t_fixed)
        self.r_eff, self.horizon = r_eff, horizon

    def step(self, t, received, rss, dist, v_radial):
        self.miss = 0 if received else self.miss + 1
        let, _ = let_lower_bound(dist, v_radial, self.r_eff, gps_sigma=0.0)
        if self.miss >= self.k:
            self.state = BROKEN
        elif received:
            self.state = DEGRADING if let < self.horizon else STABLE
        return self.state


class RssiLetEstimator(TimeoutEstimator):
    """OLSR+-style composite: normalised RSSI margin and LET combined into one score."""

    def __init__(self, rss_th, r_eff, horizon=5.0, k=3, t_fixed=1.0, w=0.5, score_th=0.5):
        super().__init__(k, t_fixed)
        self.rss_th, self.r_eff, self.horizon = rss_th, r_eff, horizon
        self.w, self.score_th, self.last = w, score_th, None

    def step(self, t, received, rss, dist, v_radial):
        self.miss = 0 if received else self.miss + 1
        if received:
            self.last = rss
        let, _ = let_lower_bound(dist, v_radial, self.r_eff, gps_sigma=0.0)
        q_rss = np.clip((self.last - self.rss_th) / 12.0, 0, 1) if self.last is not None else 0
        q_let = np.clip(let / (3 * self.horizon), 0, 1) if np.isfinite(let) else 1.0
        score = self.w * q_rss + (1 - self.w) * q_let
        if self.miss >= self.k:
            self.state = BROKEN
        elif received:
            self.state = DEGRADING if score < self.score_th else STABLE
        return self.state


class Rfc3626HysteresisEstimator(TimeoutEstimator):
    """OLSR link hysteresis (RFC 3626, Sec. 14.3): link quality L is updated on every
    expected HELLO, L <- (1 - s) L + s on reception and L <- (1 - s) L on a miss; the link
    becomes usable when L > high and lost when L < low (defaults 0.5, 0.8, 0.3)."""

    def __init__(self, scaling=0.5, high=0.8, low=0.3, t_fixed=1.0):
        super().__init__(k=10 ** 6, t_fixed=t_fixed)
        self.s, self.high, self.low, self.q = scaling, high, low, 1.0

    def step(self, t, received, rss, dist, v_radial):
        self.q = (1 - self.s) * self.q + (self.s if received else 0.0)
        if self.state == STABLE and self.q < self.low:
            self.state = BROKEN
        elif self.state == BROKEN and self.q > self.high:
            self.state = STABLE
        return self.state
