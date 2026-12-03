"""Method registry shared by the simulation experiments."""
import json
import os

from baselines.hello_schemes import SCHEMES
from estimator.link_state import FourStateEstimator, TimeoutEstimator

SIM_PARAMS = "results/sim_params.json"
DEFAULT_PRM = dict(k_stable=5, k_mid=4, k_deg=3, m_recover=2, pdr_stable=0.6,
                   m_enter=3.0, m_exit=5.0, slope_th=-1.5)


def proposed_params():
    if os.path.exists(SIM_PARAMS):
        with open(SIM_PARAMS) as fh:
            return json.load(fh)["proposed"]
    return dict(DEFAULT_PRM)


def proposed(prm, adaptive, proactive=True, penalty=1.5, terrain_aware=False):
    return dict(factory=lambda th, r: FourStateEstimator(
        th, r, adaptive=adaptive, t_fixed=1.0, slope_on_ewma=True, **prm),
        proactive=proactive, degrading_penalty=penalty, terrain_aware=terrain_aware)


def all_methods(prm=None):
    prm = prm or proposed_params()
    m = {
        "OLSR (HELLO 2 s)": dict(factory=lambda th, r: TimeoutEstimator(k=3, t_fixed=2.0)),
        "Fixed HELLO 1 s": dict(factory=lambda th, r: TimeoutEstimator(k=3, t_fixed=1.0)),
    }
    for name, cls in SCHEMES.items():
        m[name] = dict(factory=lambda th, r, cls=cls: cls(r))
    m["Proposed (fixed T = 1 s)"] = proposed(prm, adaptive=False)
    m["Proposed (adaptive T)"] = proposed(prm, adaptive=True)
    m["Proposed (terrain-aware adaptive T)"] = proposed(prm, adaptive=True, terrain_aware=True)
    return m
