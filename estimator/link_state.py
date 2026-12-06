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


def let_lower_bound(dist, v_radial, r_eff, gps_sigma=3.0, dt_vel=1.0, sig_d=None, sig_v=None,
                    z=Z_EPS, form="linear"):
    """Kinematic residual link lifetime and its lower confidence bound (s).

    LET = (R_eff - d) / v_r for an opening link (v_r > 0), inf otherwise.
    First-order propagation: Var(LET) = (sig_d^2 + LET^2 sig_v^2) / v_r^2, where sig_d and
    sig_v are the standard deviations of the estimated distance and radial speed.
    Legacy call (sig_d = sig_v = None, used up to stage 9): sig_d = gps_sigma and
    sig_v = sqrt(2) gps_sigma / dt_vel. Stage 10: independent GNSS errors at both
    UAVs give sig_d = sqrt(2) gps_sigma; sig_v is that of the velocity source (GNSS Doppler,
    or 2 gps_sigma / dt_vel for finite differences of positions).
    """
    if sig_d is None:
        sig_d = gps_sigma
    if sig_v is None:
        sig_v = np.sqrt(2.0) * gps_sigma / dt_vel
    if form == "worst":
        # stage 13: quantile bound without linearisation. With the distance at its lower and
        # the average radial speed at its upper one-sided quantile, the lifetime is at least
        # (R - d - z sig_d) / (v_r + z sig_v); finite whenever v_r + z sig_v > 0, so slowly
        # opening and closing links near the range edge are also bounded, and the bound does
        # not collapse to zero for 0 < v_r < z sig_v as the first-order form does.
        if v_radial is None or not np.isfinite(v_radial):
            return np.inf, np.inf
        let = max(r_eff - dist, 0.0) / v_radial if v_radial > 0.05 else np.inf
        v_hi = v_radial + z * sig_v
        if v_hi <= 0.05:
            return let, np.inf
        return let, max(r_eff - dist - z * sig_d, 0.0) / v_hi
    if v_radial is None or not np.isfinite(v_radial) or v_radial <= 0.05:
        return np.inf, np.inf
    let = max(r_eff - dist, 0.0) / v_radial
    sig_let = np.sqrt(sig_d ** 2 + (let * sig_v) ** 2) / v_radial
    return let, max(let - z * sig_let, 0.0)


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
                 use=("pdr", "margin", "slope", "let"), tblk_mode="state",
                 z=Z_EPS, early_degrade=None, window_s=None, use_tsnr=True,
                 bound_form="linear"):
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
        # stage 10 options (defaults reproduce stages 3-9):
        #   noise         (sig_d, sig_v) of the distance / radial speed fed to the LET bound;
        #                 set by the simulator for noise-aware methods (None = legacy formula)
        #   z             one-sided quantile of the bound (1.645 -> 95 %)
        #   early_degrade Stable -> Degrading on the first miss (None = only when adaptive)
        #   window_s      observation window in seconds instead of slots; the EWMA weight is
        #                 then scaled to a 1 s reference step
        #   use_tsnr      include the SNR-trend lifetime t_snr in L_low
        self.noise, self.z, self.window_s, self.use_tsnr = None, z, window_s, use_tsnr
        self.bound_form = bound_form            # "linear" (first order) or "worst" (stage 13)
        self.early_degrade = adaptive if early_degrade is None else early_degrade
        self.t_last = None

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
        alpha = p["alpha"]
        if self.window_s is not None:
            step = 1.0 if self.t_last is None else max(t - self.t_last, 1e-3)
            alpha = 1.0 - (1.0 - alpha) ** step
            self.t_last = t
        if received:
            self.ewma = rss if self.ewma is None else alpha * rss + (1 - alpha) * self.ewma
        if self.window_s is not None and self.hist.maxlen is not None:
            self.hist = deque(self.hist)                 # unbounded; pruned by age below
        self.hist.append((t, received, self.ewma if (self.slope_on_ewma and received) else rss))
        if self.window_s is not None:
            while len(self.hist) > 1 and self.hist[0][0] < t - self.window_s:
                self.hist.popleft()
        if received:
            self.miss, self.good = 0, self.good + 1
        else:
            self.miss, self.good = self.miss + 1, 0

        pdr = np.mean([ok for _, ok, _ in self.hist])
        slope = self._slope()
        if self.noise is None and self.z == Z_EPS and self.bound_form == "linear":
            _, let_low = let_lower_bound(dist, v_radial, p["r_eff"])
        else:
            sd, sv = self.noise if self.noise is not None else (None, None)
            _, let_low = let_lower_bound(dist, v_radial, p["r_eff"], sig_d=sd, sig_v=sv, z=self.z,
                                         form=self.bound_form)
        t_snr = np.inf
        if self.use_tsnr and self.ewma is not None and slope < 0:
            t_snr = max(self.ewma - p["rss_th"], 0.0) / (-slope)
        t_blk = self.ext_lifetime
        self.l_low = min(let_low, t_snr, t_blk) if self.state != STABLE else min(let_low, t_blk)
        self.inputs = (dist, v_radial, t_snr, self.state != STABLE)   # for coverage checks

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
            elif s == STABLE and (warn or (self.early_degrade and self.miss >= 1)):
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


# ---------------------------------------------------------------- stage 12 baselines
class TimeoutSoftEstimator(TimeoutEstimator):
    """Timeout neighbour sensing with the same soft routing signal as the proposed method:
    a link with 1 <= c < k consecutive misses is Degrading (penalised, still usable), a link
    is Broken after k misses, and a Broken link that is heard again is Recovering (last
    resort) until a second consecutive HELLO arrives. Isolates the routing penalties from
    the estimator."""

    def __init__(self, k=3, t_fixed=1.0, m_recover=2):
        super().__init__(k, t_fixed)
        self.m_recover, self.good = m_recover, 0

    def step(self, t, received, rss, dist, v_radial):
        if received:
            self.miss, self.good = 0, self.good + 1
            if self.state in (BROKEN, RECOVERING):
                self.state = STABLE if self.good >= self.m_recover else RECOVERING
            else:
                self.state = STABLE
        else:
            self.miss, self.good = self.miss + 1, 0
            if self.miss >= self.k:
                self.state = BROKEN
            elif self.state == STABLE:
                self.state = DEGRADING
        return self.state


class Rfc3626SoftEstimator(Rfc3626HysteresisEstimator):
    """RFC 3626 hysteresis with a soft signal: a usable link whose quality is below the
    acceptance threshold is Degrading (penalised in routing)."""

    def step(self, t, received, rss, dist, v_radial):
        self.q = (1 - self.s) * self.q + (self.s if received else 0.0)
        if self.state in (STABLE, DEGRADING):
            if self.q < self.low:
                self.state = BROKEN
            else:
                self.state = STABLE if self.q >= self.high else DEGRADING
        elif self.q > self.high:
            self.state = STABLE
        return self.state


class KalmanThreeStageEstimator(TimeoutEstimator):
    """Three-stage hysteresis on a Kalman-filtered SNR trend with a look-ahead penalty, in
    the style of Zhang et al. (BATMAN-adv, 2026), re-implemented: constant-velocity Kalman
    filter on SNR [level, slope]; the SNR predicted H s ahead decides Stable (above
    gamma50 + m_out) or Degrading (below gamma50 + m_in, penalised); Broken after k
    consecutive misses; fixed interval, no Recovering state, no kinematic lifetime."""

    def __init__(self, rss_th, k=3, t_fixed=1.0, horizon=3.0, m_in=2.0, m_out=4.0,
                 q_level=0.5, q_slope=0.2, r_meas=9.0):
        super().__init__(k, t_fixed)
        self.th, self.h, self.m_in, self.m_out = rss_th, horizon, m_in, m_out
        self.qd = np.diag([q_level, q_slope])
        self.r = r_meas
        self.x, self.P, self.t_last = None, None, None

    def step(self, t, received, rss, dist, v_radial):
        if self.x is not None:
            dt = max(t - self.t_last, 1e-3)
            F = np.array([[1.0, dt], [0.0, 1.0]])
            self.x = F @ self.x
            self.P = F @ self.P @ F.T + self.qd * dt
            self.t_last = t
        if received:
            self.miss = 0
            if self.x is None:
                self.x, self.P, self.t_last = np.array([rss, 0.0]), np.diag([self.r, 1.0]), t
            else:
                S = self.P[0, 0] + self.r
                K = self.P[:, 0] / S
                self.x = self.x + K * (rss - self.x[0])
                self.P = self.P - np.outer(K, self.P[0, :])
            pred = self.x[0] + max(self.x[1], -5.0) * self.h
            if self.state == BROKEN:
                self.state = DEGRADING if pred < self.th + self.m_out else STABLE
            elif pred < self.th + self.m_in:
                self.state = DEGRADING
            elif pred >= self.th + self.m_out:
                self.state = STABLE
        else:
            self.miss += 1
            if self.miss >= self.k:
                self.state = BROKEN
        return self.state
