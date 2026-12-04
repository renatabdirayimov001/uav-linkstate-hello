"""Reference adaptive-HELLO schemes from the literature, re-implemented in a common form.

All use the standard neighbour-sensing rule (link lost after k = 3 missed HELLOs) and
differ only in how the HELLO interval is chosen. Simplifications are stated per class
and must be reported in the paper.
"""
from collections import deque

import numpy as np

from estimator.link_state import TimeoutEstimator, let_lower_bound


class _AdaptiveTimeout(TimeoutEstimator):
    t_min, t_max = 0.5, 3.0

    def __init__(self, r_eff, k=3, t_scale=1.0):
        super().__init__(k=k, t_fixed=1.0)
        self.r_eff, self.T = r_eff, 1.0
        self.t_scale = t_scale                  # tuning knob: multiplies the rule's interval

    def step(self, t, received, rss, dist, v_radial):
        s = super().step(t, received, rss, dist, v_radial)
        if received:
            self.T = float(np.clip(self.t_scale * self.rule(t, dist, v_radial), self.t_min, self.t_max))
        return s

    def next_interval(self):
        return self.T


class EEHello(_AdaptiveTimeout):
    """Speed-based (EE-Hello, IEEE Access 2019): send a HELLO after the neighbour has moved
    a fixed fraction (10 %) of the communication range; relative speed replaces own speed."""

    def rule(self, t, dist, vr):
        return 0.1 * self.r_eff / max(abs(vr), 1.0)


class OlsrSLD(_AdaptiveTimeout):
    """Shortest-link-duration rule: interval = LET / k (kinematic, no uncertainty)."""

    def rule(self, t, dist, vr):
        let, _ = let_lower_bound(dist, vr, self.r_eff, gps_sigma=0.0)
        return let / self.k if np.isfinite(let) else self.t_max


class LetCdf(_AdaptiveTimeout):
    """Link-duration distribution (IEEE IoT J 2026), simplified: interval = 30th percentile
    of recent LET samples of the link divided by k (offline PSO / Q-learning omitted)."""

    def __init__(self, r_eff, k=3, p=0.3, t_scale=1.0):
        super().__init__(r_eff, k, t_scale)
        self.p, self.lets = p, deque(maxlen=10)

    def rule(self, t, dist, vr):
        let, _ = let_lower_bound(dist, vr, self.r_eff, gps_sigma=0.0)
        self.lets.append(min(let, 60.0))
        return np.quantile(self.lets, self.p) / self.k


class PredictionError(_AdaptiveTimeout):
    """Prediction-error rule (SFA-OLSR / GPSR+ style): the interval shrinks when the distance
    predicted from the previous HELLO deviates from the measured one."""

    def __init__(self, r_eff, k=3, scale_m=10.0, t_scale=1.0):
        super().__init__(r_eff, k, t_scale)
        self.scale, self.prev = scale_m, None

    def rule(self, t, dist, vr):
        if self.prev is None:
            self.prev = (t, dist, vr)
            return self.t_max
        t0, d0, v0 = self.prev
        err = abs(d0 + v0 * (t - t0) - dist)
        self.prev = (t, dist, vr)
        return self.t_max * np.exp(-err / self.scale)


class FuzzyBeacon(_AdaptiveTimeout):
    """ABNT-style fuzzy beaconing (PPNA 2022), reduced to its mobility input:
    low / medium / high relative speed -> 3 / 1.5 / 0.5 s (buffer and energy inputs omitted)."""

    def rule(self, t, dist, vr):
        v = abs(vr)
        return 3.0 if v < 3 else (1.5 if v < 8 else 0.5)


SCHEMES = {
    "EE-Hello": EEHello,
    "OLSR-SLD": OlsrSLD,
    "LET-CDF": LetCdf,
    "Prediction-error (SFA-OLSR)": PredictionError,
    "Fuzzy beacon (ABNT)": FuzzyBeacon,
}
