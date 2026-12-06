"""Method registry shared by the simulation experiments."""
import json
import os

from baselines.hello_schemes import SCHEMES
from estimator.link_state import FourStateEstimator, TimeoutEstimator

SIM_PARAMS = "results/sim_params.json"
BASE_PARAMS = "results/baseline_params.json"     # written by stage8 --part tune
DEFAULT_PRM = dict(k_stable=5, k_mid=4, k_deg=3, m_recover=2, pdr_stable=0.6,
                   m_enter=3.0, m_exit=5.0, slope_th=-1.5)


def proposed_params():
    if os.path.exists(SIM_PARAMS):
        with open(SIM_PARAMS) as fh:
            return json.load(fh)["proposed"]
    return dict(DEFAULT_PRM)


def baseline_params():
    """Tuned keyword arguments per baseline ({} = published defaults)."""
    if os.path.exists(BASE_PARAMS):
        with open(BASE_PARAMS) as fh:
            return json.load(fh)
    return {}


def proposed(prm, adaptive, proactive=True, penalty=1.5, terrain_aware=False, t_fixed=1.0, **est_kw):
    kw = dict(prm)
    kw.update(est_kw)
    return dict(factory=lambda th, r: FourStateEstimator(
        th, r, adaptive=adaptive, t_fixed=t_fixed, slope_on_ewma=True, **kw),
        proactive=proactive, degrading_penalty=penalty, terrain_aware=terrain_aware)


def timeout(k=3, t=1.0):
    return dict(factory=lambda th, r: TimeoutEstimator(k=k, t_fixed=t))


def baseline(cls, **kw):
    return dict(factory=lambda th, r: cls(r, **kw))


def all_methods(prm=None, base=None):
    prm = prm or proposed_params()
    base = baseline_params() if base is None else base
    m = {
        "OLSR (HELLO 2 s)": timeout(t=2.0, **base.get("OLSR (HELLO 2 s)", {})),
        "Fixed HELLO 1 s": timeout(t=1.0, **base.get("Fixed HELLO 1 s", {})),
    }
    for name, cls in SCHEMES.items():
        m[name] = baseline(cls, **base.get(name, {}))
    m["Proposed (fixed T = 1 s)"] = proposed(prm, adaptive=False)
    m["Proposed (adaptive T)"] = proposed(prm, adaptive=True)
    m["Proposed (terrain-aware adaptive T)"] = proposed(prm, adaptive=True, terrain_aware=True)
    return m


def stage8_variants(prm=None):
    """Ablation, fixed-interval sweep and new variants (all use the tuned estimator)."""
    prm = prm or proposed_params()
    k_flat = dict(k_stable=3, k_mid=3, k_deg=3)
    v = {
        "Abl: full (T = 1 s)": proposed(prm, adaptive=False),
        "Abl: no PDR input": proposed(prm, adaptive=False, use=("margin", "slope", "let")),
        "Abl: no SNR margin": proposed(prm, adaptive=False, use=("pdr", "slope", "let")),
        "Abl: no SNR slope": proposed(prm, adaptive=False, use=("pdr", "margin", "let")),
        "Abl: no LET bound": proposed(prm, adaptive=False, use=("pdr", "margin", "slope")),
        "Abl: no hysteresis": proposed(dict(prm, m_exit=prm["m_enter"]), adaptive=False),
        "Abl: fixed k = 3": proposed(dict(prm, **k_flat), adaptive=False),
        "Abl: no fast recovery": proposed(prm, adaptive=False, fast_recover=False),
        "Abl: no soft penalties": proposed(prm, adaptive=False, proactive=False),
        "Fixed HELLO 1.5 s": timeout(t=1.5),
        "Proposed (adaptive T, T_max = 2 s)": proposed(prm, adaptive=True, t_max=2.0),
        "Proposed (terrain T only)": proposed(prm, adaptive=True, terrain_aware=True,
                                              tblk_mode="interval"),
    }
    for T in (1.5, 2.0, 2.5, 3.0):
        v[f"Proposed (fixed T = {T:g} s)"] = proposed(prm, adaptive=False, t_fixed=T)
    return v


# ------------------------------------------------------------------ stage 10
REV_PARAMS = "results/stage10_params.json"       # tuned RFC 3626 / speed-cap settings


def stage10_params():
    if os.path.exists(REV_PARAMS):
        with open(REV_PARAMS) as fh:
            return json.load(fh)
    return {"RFC 3626 hysteresis": dict(scaling=0.5, t_fixed=1.0), "tmax_vref": 20.0,
            "sigma_man": 3.0}


def rfc3626(scaling=0.5, t_fixed=1.0):
    from estimator.link_state import Rfc3626HysteresisEstimator
    return dict(factory=lambda th, r: Rfc3626HysteresisEstimator(scaling=scaling, t_fixed=t_fixed))


def proposed_v2(prm, adaptive, interval_mode="request", noise_aware=True, t_fixed=1.0,
                 penalty=1.5, node_rule="critical", tmax_vref=None, sigma_man=None, **est_kw):
    """Proposed method (stage 10): noise-aware LET bound and, for the adaptive interval,
    receiver-requested intervals carried in the HELLOs (interval_mode = "request")."""
    m = proposed(prm, adaptive=adaptive, penalty=penalty, t_fixed=t_fixed, **est_kw)
    m.update(noise_aware=noise_aware, interval_mode=interval_mode if adaptive else "own",
             node_rule=node_rule, adaptive_stats=adaptive,
             t_min=est_kw.get("t_min", 1.0), tmax_vref=tmax_vref,
             sigma_man=stage10_params()["sigma_man"] if sigma_man is None else sigma_man)
    return m


def stage10_methods(prm=None, base=None, rev=None):
    """Every method used in stage 10, by name."""
    prm = prm or proposed_params()
    base = baseline_params() if base is None else base
    rev = rev or stage10_params()
    m = {k: v for k, v in all_methods(prm, base).items() if not k.startswith("Proposed")}
    m["RFC 3626 hysteresis"] = rfc3626(**rev["RFC 3626 hysteresis"])
    P = lambda **kw: proposed_v2(prm, **kw)   # noqa: E731
    m["Proposed (fixed T = 1 s)"] = P(adaptive=False)
    m["Proposed (adaptive T)"] = P(adaptive=True)
    m["Proposed (adaptive T, own interval)"] = P(adaptive=True, interval_mode="own")
    m["Proposed (adaptive T, legacy bound)"] = P(adaptive=True, noise_aware=False)
    m["Proposed (adaptive T, speed cap)"] = P(adaptive=True, tmax_vref=rev["tmax_vref"])
    for T in (1.5, 2.0, 2.5, 3.0):
        m[f"Proposed (fixed T = {T:g} s)"] = P(adaptive=False, t_fixed=T)
    for T in (1.0, 1.5, 2.0, 2.5, 3.0):
        m[f"Proposed (fixed T = {T:g} s, early degrade)"] = P(adaptive=False, t_fixed=T,
                                                                early_degrade=True)
    # PDR-overhead curves of the baselines around their tuned point
    for name, cls in SCHEMES.items():
        kw = dict(base.get(name, {}))
        for sc in (0.5, 1.0, 1.5, 2.0):
            if abs(kw.get("t_scale", 1.0) - sc) > 1e-9:
                m[f"{name} (scale {sc:g})"] = baseline(cls, **dict(kw, t_scale=sc))
    k_fix = base.get("Fixed HELLO 1 s", {}).get("k", 3)
    for T in (1.5, 2.0, 2.5, 3.0):
        m[f"Fixed HELLO {T:g} s (k = {k_fix})"] = timeout(k=k_fix, t=T)
    # ablation of the interval rule
    m["IAbl: no t_snr"] = P(adaptive=True, use_tsnr=False)
    m["IAbl: min over all links"] = P(adaptive=True, node_rule="min_all")
    m["IAbl: median over all links"] = P(adaptive=True, node_rule="median_all")
    m["IAbl: no Recovering backoff"] = P(adaptive=True, growth=1.0)
    m["IAbl: T_min = 0.5 s"] = P(adaptive=True, t_min=0.5)
    m["IAbl: 8 s time window"] = P(adaptive=True, window_s=8.0)
    # sensitivity of the design constants
    m["Sens: penalty 1.2"] = P(adaptive=True, penalty=1.2)
    m["Sens: penalty 3"] = P(adaptive=True, penalty=3.0)
    m["Sens: H = 3 s"] = P(adaptive=True, horizon=3.0)
    m["Sens: H = 8 s"] = P(adaptive=True, horizon=8.0)
    m["Sens: tau_sw = 0.1 s"] = P(adaptive=True, tau_sw=0.1)
    m["Sens: tau_sw = 0.6 s"] = P(adaptive=True, tau_sw=0.6)
    m["Sens: 90% bound"] = P(adaptive=True, z=1.2816)
    m["Sens: 99% bound"] = P(adaptive=True, z=2.3263)
    return m


# ------------------------------------------------------------------ stage 12
S12_PARAMS = "results/stage12_params.json"       # tuned settings of the stage-12 baselines
S12_DEFAULTS = {
    "Timeout + soft penalties": dict(k=2, penalty=1.5),
    "RFC 3626 + soft penalties": dict(scaling=0.5, penalty=1.5),
    "NHDP + DAT metric": dict(k=3),
    "Kalman three-stage": dict(k=2, penalty=1.5),
    "Proposed (fixed T = 1 s)": dict(penalty=1.5),
}
# tuning grids (training seeds 100-102, same objective as all other baselines)
S12_GRID = {
    "Timeout + soft penalties": [dict(k=k, penalty=p) for k in (2, 3, 4) for p in (1.2, 1.5, 2.0, 3.0)],
    "RFC 3626 + soft penalties": [dict(scaling=s, penalty=p) for s in (0.3, 0.5, 0.7) for p in (1.5, 3.0)],
    "NHDP + DAT metric": [dict(k=k) for k in (2, 3, 4)],
    "Kalman three-stage": [dict(k=k, penalty=p) for k in (2, 3) for p in (1.5, 3.0)],
    # the proposed method's own Degrading penalty, tuned on the same grid (it was fixed at 1.5)
    "Proposed (fixed T = 1 s)": [dict(penalty=p) for p in (1.2, 1.5, 2.0, 3.0)],
}


def stage12_params():
    prm = {k: dict(v) for k, v in S12_DEFAULTS.items()}
    if os.path.exists(S12_PARAMS):
        with open(S12_PARAMS) as fh:
            prm.update(json.load(fh))
    return prm


def stage12_baseline(name, **kw):
    from estimator.link_state import (KalmanThreeStageEstimator, Rfc3626SoftEstimator,
                                      TimeoutSoftEstimator)
    kw = dict(kw)
    pen = kw.pop("penalty", 1.5)
    if name == "Timeout + soft penalties":
        k = kw["k"]
        return dict(factory=lambda th, r: TimeoutSoftEstimator(k=k, t_fixed=1.0),
                    proactive=True, degrading_penalty=pen, recovering_penalty=10.0)
    if name == "RFC 3626 + soft penalties":
        s = kw["scaling"]
        return dict(factory=lambda th, r: Rfc3626SoftEstimator(scaling=s, t_fixed=1.0),
                    proactive=True, degrading_penalty=pen)
    if name == "NHDP + DAT metric":
        k = kw["k"]
        return dict(factory=lambda th, r: TimeoutEstimator(k=k, t_fixed=1.0), metric="dat")
    if name == "Kalman three-stage":
        k = kw["k"]
        return dict(factory=lambda th, r: KalmanThreeStageEstimator(th, k=k, t_fixed=1.0),
                    proactive=True, degrading_penalty=pen)
    if name == "Proposed (fixed T = 1 s)":
        return proposed_v2(proposed_params(), adaptive=False, penalty=pen)
    raise KeyError(name)


def stage12_methods(prm=None):
    """Stage 12: baselines with soft routing signals / standard metrics, oracle-k timeouts
    and the estimator ablation with the calibrated bound."""
    prm = prm or proposed_params()
    s12 = stage12_params()
    m = {name: stage12_baseline(name, **s12[name]) for name in S12_DEFAULTS
         if not name.startswith("Proposed")}
    pen = s12["Proposed (fixed T = 1 s)"]["penalty"]
    m["Proposed (fixed T = 1 s), tuned penalty"] = proposed_v2(prm, adaptive=False, penalty=pen)
    m["Proposed (adaptive T), tuned penalty"] = proposed_v2(prm, adaptive=True, penalty=pen)
    m["Fixed HELLO 1 s (k = 3)"] = timeout(k=3, t=1.0)
    m["Fixed HELLO 1 s (k = 4)"] = timeout(k=4, t=1.0)
    P = lambda p=prm, **kw: proposed_v2(p, adaptive=False, **kw)   # noqa: E731
    k_flat = dict(k_stable=3, k_mid=3, k_deg=3)
    m["Abl2: full"] = P()
    m["Abl2: no soft penalties"] = P(proactive=False)
    m["Abl2: no LET bound"] = P(use=("pdr", "margin", "slope"))
    m["Abl2: single break count k = 3"] = P(p=dict(prm, **k_flat))
    m["Abl2: no SNR margin"] = P(use=("pdr", "slope", "let"))
    m["Abl2: no hysteresis"] = P(p=dict(prm, m_exit=prm["m_enter"]))
    m["Abl2: no fast recovery"] = P(fast_recover=False)
    m["Abl2: no delivery-ratio input"] = P(use=("margin", "slope", "let"))
    m["Abl2: no SNR slope"] = P(use=("pdr", "margin", "let"))
    m["Abl2: reduced (margin + LET)"] = P(use=("margin", "let"))
    return m
