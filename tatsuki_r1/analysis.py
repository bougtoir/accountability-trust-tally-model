"""Per-replicate contrasts against BASE, interaction, 95% intervals and Holm correction (plan 08)."""
import numpy as np
from scipy.stats import norm

CONTRASTS = {
    "TRUST_ONLY-BASE": {"TRUST_ONLY": 1, "BASE": -1},
    "TAU_ONLY-BASE": {"TAU_ONLY": 1, "BASE": -1},
    "BOTH-BASE": {"BOTH": 1, "BASE": -1},
    "INTERACTION": (("BOTH", "TAU_ONLY"), ("TRUST_ONLY", "BASE")),
}
Z975 = norm.ppf(0.975)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p, kind="stable")
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def contrasts(Y):
    """Y: arm -> per-replicate values. Replicates with a missing value in any arm are dropped."""
    keep = np.all([np.isfinite(Y[a]) for a in ("BASE", "TRUST_ONLY", "TAU_ONLY", "BOTH")], axis=0)
    res = {}
    for name, w in CONTRASTS.items():
        y = {a: np.asarray(Y[a], dtype=float)[keep] for a in Y}
        if name == "INTERACTION":
            # (BOTH - TAU_ONLY) - (TRUST_ONLY - BASE): exactly 0 when both pairs are identical
            (a1, a2), (b1, b2) = w
            d = (y[a1] - y[a2]) - (y[b1] - y[b2])
        else:
            (a1, c1), (a2, c2) = w.items()
            d = c1 * y[a1] + c2 * y[a2]
        n = d.size
        mean = float(d.mean())
        se = float(d.std(ddof=1) / np.sqrt(n))
        se_pop = float(d.std(ddof=0) / np.sqrt(n))  # plan 08 bound: population SD <= 1 for values in [-1, 1]
        identical = bool(np.all(d == 0))
        if se > 0:
            pval = float(2 * norm.sf(abs(mean) / se))
        else:
            pval = 1.0 if mean == 0 else 0.0
        res[name] = {"n": n, "n_dropped": int((~keep).sum()), "mean": mean, "se": se, "se_pop": se_pop,
                     "ci_lo": mean - Z975 * se, "ci_hi": mean + Z975 * se, "p": pval, "identical": identical}
    adj = holm([res[n]["p"] for n in CONTRASTS])
    for n, a in zip(CONTRASTS, adj):
        res[n]["p_holm"] = a
    return res
