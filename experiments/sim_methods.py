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
