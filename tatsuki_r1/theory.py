"""Regime B: analytic pledge-choice incentive (contract 04-05). No Monte Carlo.

x_A(s) = d0 + a_trust*beta*(s-1) + a_tau*ln(s) is the log ratio W_j/W_r against an unassessed rival.
Two payoffs are kept separate: smooth = L(x) (analytic proxy) and indicator = 1[x>0] + 1/2*1[x=0].
"""
import itertools

import numpy as np
from scipy.special import expit

from . import config
from .model import ARMS

SIGN_TOL = 1e-12


def x_A(s, d0, beta, a_trust, a_tau):
    s = np.asarray(s, dtype=float)
    with np.errstate(divide="ignore"):
        log_s = np.log(s) if a_tau else np.zeros_like(s)
    return d0 + a_trust * beta * (s - 1.0) + log_s


def payoff_smooth(x):
    return expit(x)


def payoff_indicator(x):
    x = np.asarray(x, dtype=float)
    return np.where(x > 0, 1.0, np.where(x == 0, 0.5, 0.0))


PAYOFFS = {"smooth": payoff_smooth, "indicator": payoff_indicator}


def expected_payoff(dist, arm, d0, beta, payoff):
    """E_F[pi_A(S)] for a discrete distribution [(s, prob), ...]; never pi_A(E[S])."""
    a_trust, a_tau = ARMS[arm]
    s = np.array([d[0] for d in dist], dtype=float)
    w = np.array([d[1] for d in dist], dtype=float)
    return float(np.sum(w * PAYOFFS[payoff](x_A(s, d0, beta, a_trust, a_tau))))


def delta(dist_M, dist_O, arm, d0, beta, payoff):
    return expected_payoff(dist_M, arm, d0, beta, payoff) - expected_payoff(dist_O, arm, d0, beta, payoff)


def choose(B, dp, delta_A):
    """M iff D = -B + delta*p_next*Delta >= 0 (tie to M, declared)."""
    return "M" if -B + dp * delta_A >= 0 else "O"


def _sign(v):
    return 0 if abs(v) <= SIGN_TOL else (1 if v > 0 else -1)


def named_cases(cfg=None):
    cfg = cfg or config.load_frozen()
    return {n: {"d0": c["d0"], "beta": c["beta"], "dist_M": c["M"], "dist_O": c["O"]}
            for n, c in cfg["regime_B"]["named_cases"].items()}


def case_table(case):
    res = {}
    for payoff in PAYOFFS:
        res[payoff] = {a: delta(case["dist_M"], case["dist_O"], a, case["d0"], case["beta"], payoff) for a in ARMS}
    sb = {pf: _sign(res[pf]["BOTH"] - max(res[pf]["TRUST_ONLY"], res[pf]["TAU_ONLY"])) for pf in PAYOFFS}
    arm_signs = {pf: {a: _sign(res[pf][a]) for a in ARMS} for pf in PAYOFFS}
    res["sign_both_minus_best_single"] = sb
    res["arm_signs"] = arm_signs
    res["payoff_dependent"] = sb["smooth"] != sb["indicator"]
    res["arm_sign_differs"] = {a: arm_signs["smooth"][a] != arm_signs["indicator"][a] for a in ARMS}
    return res


def grid_rows(cfg=None):
    """Full regime-B grid: Delta, D and the chosen pledge per arm and payoff."""
    cfg = cfg or config.load_frozen()
    B_ = cfg["regime_B"]
    pledges = [(f"det_{m}_{o}", [[m, 1.0]], [[o, 1.0]]) for m, o in B_["pledges"]["deterministic"]]
    lot = B_["pledges"]["P6_lottery"]
    pledges.append(("P6_lottery", lot["M"], lot["O"]))
    rows = []
    for (name, dM, dO), d0, beta in itertools.product(pledges, B_["d0"], B_["beta"]):
        t = case_table({"d0": d0, "beta": beta, "dist_M": dM, "dist_O": dO})
        for payoff in PAYOFFS:
            for arm in ARMS:
                dA = t[payoff][arm]
                for B, dp in itertools.product(B_["B"], B_["delta_p_next"]):
                    rows.append({"pledges": name, "d0": d0, "beta": beta, "payoff": payoff, "arm": arm,
                                 "B": B, "delta_p_next": dp, "Delta": dA, "D": -B + dp * dA, "choice": choose(B, dp, dA),
                                 "choice_payoff_dependent": choose(B, dp, t["smooth"][arm]) != choose(B, dp, t["indicator"][arm]),
                                 "sign_BOTH_minus_best_single": t["sign_both_minus_best_single"][payoff],
                                 "payoff_dependent_BOTH_vs_single": t["payoff_dependent"],
                                 "arm_sign_payoff_dependent": t["arm_sign_differs"][arm]})
    return rows


def m_region_summary(rows):
    """Per pledge pair, d0, beta, arm and payoff: number of (B, delta_p_next) keys choosing M, and how many differ by payoff."""
    acc = {}
    for r in rows:
        k = (r["pledges"], r["d0"], r["beta"], r["arm"], r["payoff"])
        a = acc.setdefault(k, {"n_keys": 0, "n_M": 0, "n_choice_payoff_dependent": 0})
        a["n_keys"] += 1
        a["n_M"] += r["choice"] == "M"
        a["n_choice_payoff_dependent"] += bool(r["choice_payoff_dependent"])
    return [dict(zip(("pledges", "d0", "beta", "arm", "payoff"), k), **v) for k, v in acc.items()]


# Choice statements of contract 05 P5 at benefit values that are not on the frozen grid (delta_p_next = 1).
NAMED_CHOICE_POINTS = (("C1", 0.15, 1.0), ("C1", 0.20, 1.0), ("C2", 0.15, 1.0))


def named_choice_rows(cfg=None):
    cases = named_cases(cfg)
    rows = []
    for name, B, dp in NAMED_CHOICE_POINTS:
        t = case_table(cases[name])
        for arm in ARMS:
            ch = {pf: choose(B, dp, t[pf][arm]) for pf in PAYOFFS}
            for pf in PAYOFFS:
                rows.append({"case": name, "B": B, "delta_p_next": dp, "payoff": pf, "arm": arm,
                             "Delta": t[pf][arm], "choice": ch[pf], "choice_payoff_dependent": ch["smooth"] != ch["indicator"]})
    return rows
