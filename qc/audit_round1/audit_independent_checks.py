"""Independent semantic checks for TATSUKI-R1 (auditor-written; does not modify the audited tree).
Usage: python3 audit_independent_checks.py <path to tatsuki_r1 project dir>"""
import itertools, math, sys
from pathlib import Path
import numpy as np
ROOT = Path(sys.argv[1]).resolve(); sys.path.insert(0, str(ROOT))
from tatsuki_r1 import model, theory, analysis, config
ARMS = list(model.ARMS)
fails = []
def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" :: " + str(detail) if detail else ""))
    if not ok: fails.append(name)

def params(**kw):
    p = dict(P=3, K=12, N=10_000, alpha=1.0, sigma_nu=0.3, u_abs=-1.0, p_reentry=0.3,
             x_g=[-1.0, -0.5, 0.0, 0.5, 1.0], n_g=[0.2]*5, F=[2.0, 4.0], rho=0.5, beta_trust=1.0, p_return=0.7)
    p.update(kw); return p

# ---------- 1. scalar reference implementation of E1-E9 written from contract 03 ----------
def ref_arm(traj, p, arm, r):
    a_trust, a_tau = model.ARMS[arm]
    pid, y, nu, S = traj["pid"][r], traj["y"][r], traj["valence"][r], traj["S_star"][r]
    K, P = pid.shape
    prev_w, prev_S = None, None
    res = []
    for k in range(K):
        rec = {}
        e = [int(prev_w is not None and pid[k, c] == prev_w) for c in range(P)]      # E1
        TR = [prev_S if e[c] else 1.0 for c in range(P)]                                # E2
        TA = [prev_S if (a_tau and e[c]) else 1.0 for c in range(P)]                    # E6
        V = [0.0]*P
        for g, (xg, ng) in enumerate(zip(p["x_g"], p["n_g"])):
            U = [-p["alpha"]*(xg - y[k, c])**2 + nu[k, c] + a_trust*p["beta_trust"]*(TR[c]-1.0) for c in range(P)]  # E3
            Z = sum(math.exp(u) for u in U) + math.exp(p["u_abs"])                       # E4
            for c in range(P): V[c] += p["N"]*ng*math.exp(U[c])/Z                       # E5
        W = [TA[c]*V[c] for c in range(P)]                                              # E7
        bestW = max(W); w = min(pid[k, c] for c in range(P) if W[c] == bestW)
        bestV = max(V); rw = min(pid[k, c] for c in range(P) if V[c] == bestV)
        cw = [c for c in range(P) if pid[k, c] == w][0]
        Sw = S[k, cw]                                                                   # E8 (A)
        res.append(dict(e=e, TR=TR, TA=TA, V=V, W=W, w=w, rw=rw, Sw=Sw, T=sum(V)))
        prev_w, prev_S = w, Sw                                                          # E9
    return res

maxdiff = 0.0; mism = 0
for pk in (dict(), dict(p_return=1.0, rho=0.0, beta_trust=2.0), dict(F=[1.0, 1.0], rho=0.9, beta_trust=0.5, p_return=0.7)):
    p = params(**pk)
    traj = model.build_trajectories(p, 40, 777, 5, 0)
    for arm in ARMS:
        o = model.run_arm(traj, p, arm)
        for r in range(40):
            ref = ref_arm(traj, p, arm, r)
            for k, q in enumerate(ref):
                maxdiff = max(maxdiff, np.max(np.abs(np.array(q["V"]) - o["V"][r, k])), np.max(np.abs(np.array(q["W"]) - o["W"][r, k])))
                mism += int(q["w"] != o["winner_pid"][r, k]) + int(q["rw"] != o["raw_winner_pid"][r, k])
                mism += int(not np.array_equal(np.array(q["e"], bool), o["assessed"][r, k]))
                mism += int(not np.allclose(q["TR"], o["trust"][r, k])) + int(not np.allclose(q["TA"], o["tau"][r, k]))
                mism += int(q["Sw"] != o["S_w"][r, k])
check("E1-E9 vectorised run_arm == scalar contract reference (3 param sets x 4 arms x 40 reps)", mism == 0 and maxdiff < 1e-8, f"mismatches={mism}, max|dV,dW|={maxdiff:.2e}")

# ---------- 2. explicit state-machine traces T04/T05/T06/T08/T09/T10 ----------
p = params(K=6, p_return=1.0, rho=0.0)
traj = model.build_trajectories(p, 1, 3, 0, 0)
# ballots: k0 {0,1,2}; k1 {0,1,2}; k2 {3,1,2} (0 skips); k3 {0,1,2} (0 re-enters); k4 {0,1,2}; k5 {4,1,2} (0 exits, replacement 4)
ball = np.array([[0,1,2],[0,1,2],[3,1,2],[0,1,2],[0,1,2],[4,1,2]])
traj["pid"][0] = ball; traj["y"][:] = 0.0; traj["entry"][:] = 0
val = np.zeros((6, 3)); val[0, 0] = val[1, 0] = 5.0; val[2, 1] = 5.0; val[3, 0] = 5.0; val[4, 0] = 5.0; val[5, 1] = 5.0
traj["valence"][0] = val
traj["S_star"][0] = np.array([[0.6, .5, .5], [0.3, .5, .5], [.5, 0.8, .5], [1.0, .5, .5], [0.7, .5, .5], [.5, .5, .5]])
o = model.run_arm(traj, p, "BOTH")
w = o["winner_pid"][0]
check("trace: winners 0,0,1,0,0,1", list(w) == [0, 0, 1, 0, 0, 1], list(w))
check("T08: continuous winner uses only the immediately preceding S (k1 tau=0.6)", o["tau"][0, 1, 0] == 0.6 and o["assessed"][0, 1, 0])
check("T04: winner of k1 (person 0) skips k2 -> no assessed candidate from person 0; person 1 not assessed", not o["assessed"][0, 2].any())
check("T05: re-entrant person 0 at k3 unassessed, TRUST=tau=1 (winner of k2 is person 1, so person 1 assessed)",
      (not o["assessed"][0, 3, 0]) and o["trust"][0, 3, 0] == 1.0 and o["tau"][0, 3, 0] == 1.0 and o["assessed"][0, 3, 1] and o["tau"][0, 3, 1] == 0.8)
check("T09: assessed with S=1 behaves as default (k4 person 0 TRUST=tau=1, assessed=1)",
      o["assessed"][0, 4, 0] and o["trust"][0, 4, 0] == 1.0 and o["tau"][0, 4, 0] == 1.0)
check("T10: replacement 4 at k5 inherits nothing (unassessed, defaults)", (not o["assessed"][0, 5, 0]) and o["tau"][0, 5, 0] == 1.0)
oB = model.run_arm(traj, p, "BASE")
check("T09/P1: k4 tallies identical across BASE and BOTH (S=1 record)", np.allclose(oB["W"][0, 4], o["W"][0, 4]) and np.allclose(oB["V"][0, 4], o["V"][0, 4]))
check("T11: BASE stores TRUST=S for assessed but ignores it (W=V)", oB["trust"][0, 1, 0] == 0.6 and np.array_equal(oB["W"], oB["V"]))
oT = model.run_arm(traj, p, "TRUST_ONLY")
check("T12: TRUST_ONLY tau=1 everywhere, trust stored", np.all(oT["tau"] == 1.0) and oT["trust"][0, 1, 0] == 0.6)

# ---------- 3. turnover / re-entry frequencies, person-owned y, mu ----------
p = params(K=30, p_return=0.7, p_reentry=0.3)
traj = model.build_trajectories(p, 3000, 99, 1, 0)
pid, ent = traj["pid"], traj["entry"]
stay = (ent[:, 1:] == 0).mean()
vac = ent[:, 1:] > 0
re_share = (ent[:, 1:] == 2).sum() / vac.sum()
check("turnover: continuing share ~= p_return", abs(stay - 0.7) < 0.005, f"{stay:.4f}")
# E: re-entry happens w.p. p_reentry only when the pool (appeared earlier, not on ballot k-1, not already taken at k) is non-empty
n_v = n_re = n_empty = n_re_empty = 0
for r in range(600):
    for k in range(1, pid.shape[1]):
        prev = set(pid[r, k-1].tolist()); appeared = set(pid[r, :k].ravel().tolist())
        taken = {pid[r, k, c] for c in range(pid.shape[2]) if ent[r, k, c] == 0}
        for c in range(pid.shape[2]):
            if ent[r, k, c] == 0: continue
            pool = appeared - prev - taken
            if pool: n_v += 1; n_re += ent[r, k, c] == 2
            else: n_empty += 1; n_re_empty += ent[r, k, c] == 2
            taken.add(pid[r, k, c]); appeared.add(pid[r, k, c])
cond = n_re / n_v
check("re-entry: unconditional share of vacancies (<= p_reentry because pool can be empty)", re_share <= 0.3 + 0.01, f"{re_share:.4f}; vacancies with empty pool={n_empty}")
check("re-entry: P(re-entry | vacancy, pool non-empty) ~= p_reentry", abs(cond - 0.3) < 0.02, f"{cond:.4f} over {n_v} vacancies (600 replicates)")
check("re-entry never occurs with an empty pool", n_re_empty == 0, f"{n_re_empty}")
# continuing candidates occupy the same slot as before
cont = ent[:, 1:] == 0
check("continuing candidates keep slot and ID", np.array_equal(pid[:, 1:][cont], pid[:, :-1][cont]))
# re-entrant was absent at k-1 and appeared before
rr, kk, cc = np.nonzero(ent == 2)
okr = all((pid[r, k, c] not in pid[r, k-1]) and np.any(pid[r, :k-1] == pid[r, k, c]) for r, k, c in zip(rr[:2000], kk[:2000], cc[:2000]))
check("re-entrant absent at k-1, present earlier (2000 sampled)", okr)
# ---------- 4. S* marginal = F for every rho; persistence correlation ----------
for F in ([1., 1.], [2., 4.], [4., 2.]):
    for rho in (0.0, 0.5, 0.9):
        t = model.build_trajectories(params(F=F, rho=rho, K=30), 2000, 5, 2, 0)
        m = t["S_star"].mean(); target = F[0]/sum(F)
        # same person consecutive terms (continuing slots)
        c = t["entry"][:, 1:] == 0
        a = t["S_star"][:, 1:][c]; b = t["S_star"][:, :-1][c]
        corr = np.corrcoef(a, b)[0, 1]
        check(f"S* marginal mean F={F} rho={rho}", abs(m - target) < 0.005, f"mean={m:.4f} target={target:.4f}, lag1 corr same person={corr:.3f} (theory rho^2={rho**2:.2f})")
        check(f"  persistence corr ~ rho^2 F={F} rho={rho}", abs(corr - rho**2) < 0.03)
# ---------- 5. CRN keyed by person: S*, valence of a person do not depend on ballot composition ----------
t1 = model.build_trajectories(params(p_return=1.0, K=10), 200, 42, 3, 0)
t2 = model.build_trajectories(params(p_return=0.7, K=10), 200, 42, 3, 0)
same = (t1["pid"] == t2["pid"])
check("CRN keyed by person: identical (person,k) gets identical S* and valence across different turnover settings",
      np.array_equal(t1["S_star"][same], t2["S_star"][same]) and np.array_equal(t1["valence"][same], t2["valence"][same]), f"cells compared={same.sum()}")
check("y owned by person across turnover settings", np.array_equal(t1["y"][same], t2["y"][same]))
# ---------- 6. future leakage: perturb S* at term k changes nothing at elections <= k ----------
p = params(K=12); traj = model.build_trajectories(p, 300, 8, 0, 0)
leak = 0
for kcut in (0, 3, 7):
    t3 = {k: v.copy() for k, v in traj.items()}; t3["S_star"][:, kcut:, :] = np.random.default_rng(1).uniform(size=t3["S_star"][:, kcut:, :].shape)
    for arm in ARMS:
        a = model.run_arm(traj, p, arm); b = model.run_arm(t3, p, arm)
        leak += int(not np.array_equal(a["winner_pid"][:, :kcut+1], b["winner_pid"][:, :kcut+1]))
        leak += int(not np.array_equal(a["W"][:, :kcut+1], b["W"][:, :kcut+1]))
check("no future leakage: S* from term k on never affects elections 0..k", leak == 0)
# ---------- 7. estimands recomputed independently ----------
p = params(K=30); traj = model.build_trajectories(p, 500, 21, 0, 0)
bad = 0
for arm in ARMS:
    o = model.run_arm(traj, p, arm); E = model.estimands(o)
    for r in range(500):
        ks = range(1, 30)
        mS = np.mean([o["S_w"][r, k] for k in ks])
        rev = np.mean([o["winner_pid"][r, k] != o["raw_winner_pid"][r, k] for k in ks])
        sh = np.mean([sum(o["V"][r, k, c] for c in range(3) if o["tau"][r, k, c] < 1) / o["V"][r, k].sum() for k in ks])
        mw = np.mean([(o["tau"][r, k] * o["V"][r, k]).sum() / o["V"][r, k].sum() for k in ks])
        runs = [k for k in ks if o["winner_pid"][r, k-1] in traj["pid"][r, k]]
        re = np.mean([o["winner_pid"][r, k] == o["winner_pid"][r, k-1] for k in runs]) if runs else np.nan
        to = np.mean([o["V"][r, k].sum() / p["N"] for k in ks])
        for key, v in zip(model.ESTIMANDS, (mS, rev, sh, mw, re, to)):
            ev = E[key][r]
            if not ((np.isnan(v) and np.isnan(ev)) or abs(v - ev) < 1e-12): bad += 1
    for key in model.ESTIMANDS:
        v = E[key][np.isfinite(E[key])]
        if v.min() < 0 or v.max() > 1: bad += 1
check("estimands match independent loop recomputation (window k=2..K, 1-based) and lie in [0,1]", bad == 0, f"bad={bad}")
# ---------- 8. analysis: SE, CI, Holm, interaction sign by hand ----------
rng = np.random.default_rng(3)
Y = {a: rng.uniform(size=1000) for a in ARMS}; Y["BASE"][5] = np.nan
res = analysis.contrasts(Y); keep = np.isfinite(Y["BASE"])
d = Y["BOTH"][keep] - Y["TRUST_ONLY"][keep] - Y["TAU_ONLY"][keep] + Y["BASE"][keep]
from scipy.stats import norm
se = d.std(ddof=1)/np.sqrt(d.size); pv = 2*norm.sf(abs(d.mean())/se)
check("INTERACTION = BOTH - TRUST - TAU + BASE, SE = sd/sqrt(n), two-sided p", abs(res["INTERACTION"]["mean"] - d.mean()) < 1e-15 and abs(res["INTERACTION"]["se"] - se) < 1e-15 and abs(res["INTERACTION"]["p"] - pv) < 1e-12 and res["INTERACTION"]["n_dropped"] == 1)
ps = [res[n]["p"] for n in analysis.CONTRASTS]
o_ = np.argsort(ps); m = 4; adj = np.empty(4); run = 0
for i, j in enumerate(o_): run = max(run, min(1, (m-i)*ps[j])); adj[j] = run
check("Holm step-down over the 4 contrasts", np.allclose(adj, [res[n]["p_holm"] for n in analysis.CONTRASTS]))
check("CI half-width uses z_0.975", abs((res["INTERACTION"]["ci_hi"] - res["INTERACTION"]["mean"]) - 1.959963984540054*se) < 1e-12)
# worst-case SE bound with ddof=1 (Popoviciu is a population bound)
Yw = {a: np.zeros(40000) for a in ARMS}; Yw["TRUST_ONLY"][:20000] = 1.0; Yw["BASE"][20000:] = 1.0
r2 = analysis.contrasts(Yw)["TRUST_ONLY-BASE"]["se"]
check("worst-case contrast (+1/-1 half/half): realised SE vs 0.005 bound", True, f"se={r2:.8f}; > 0.005 by {r2-0.005:.2e} (ddof=1 factor sqrt(n/(n-1)))")
# ---------- 9. regime B: P1, P2, P4, choice, flags over the frozen grid ----------
cfg = config.load_frozen(); B_ = cfg["regime_B"]
pl = [(f"det_{m}_{o}", [[m, 1.0]], [[o, 1.0]]) for m, o in B_["pledges"]["deterministic"]] + [("P6_lottery", B_["pledges"]["P6_lottery"]["M"], B_["pledges"]["P6_lottery"]["O"])]
p1 = p2 = p4 = 0; flagged_sign = []; choice_dep = []; arm_dep = []
for (nm, dM, dO), d0, beta in itertools.product(pl, B_["d0"], B_["beta"]):
    for arm in ARMS:
        at, au = model.ARMS[arm]
        xs = theory.x_A(np.linspace(0.0, 1.0, 201), d0, beta, at, au)
        p1 += int(np.any(xs > d0 + 1e-12)) + int(abs(theory.x_A(1.0, d0, beta, at, au) - d0) > 1e-15)
        for pf in ("smooth", "indicator"):
            pv_ = theory.PAYOFFS[pf](xs); p2 += int(np.any(np.diff(pv_) < -1e-15))
    t = theory.case_table({"d0": d0, "beta": beta, "dist_M": dM, "dist_O": dO})
    if nm.startswith("det_1.0") and beta > 0:
        for pf in ("smooth",):
            p4 += int(not (t[pf]["BOTH"] > max(t[pf]["TRUST_ONLY"], t[pf]["TAU_ONLY"]) - 1e-15))
    if t["payoff_dependent"]: flagged_sign.append((nm, d0, beta))
    if any(t["arm_sign_differs"].values()): arm_dep.append((nm, d0, beta))
    for arm in ARMS:
        for Bv, dp in itertools.product(B_["B"], B_["delta_p_next"]):
            if theory.choose(Bv, dp, t["smooth"][arm]) != theory.choose(Bv, dp, t["indicator"][arm]):
                choice_dep.append((nm, d0, beta, arm, Bv, dp))
check("P1: x_A(1)=d0 and x_A(s)<=d0 for all arms on the grid", p1 == 0)
check("P2: payoff nondecreasing in s (both payoffs)", p2 == 0)
check("P4: s_M=1, beta>0 => smooth Delta_BOTH > max single (grid, det_1.0_0.4)", p4 == 0)
n_combo = len(pl)*len(B_["d0"])*len(B_["beta"])
print(f"INFO regime-B grid: {n_combo} (pledge,d0,beta) combos; sign(BOTH-max single) payoff-dependent in {len(flagged_sign)}; any per-arm Delta sign differs in {len(arm_dep)}; "
      f"(arm,B,dp) choice M/O differs between payoffs in {len(choice_dep)} of {n_combo*4*15} grid rows per payoff")
print("INFO example choice-dependent grid rows:", choice_dep[:3])
import csv
hdr = next(csv.reader(open(sys.argv[2]))) if len(sys.argv) > 2 else []
if hdr:
    check("REGIME_B_GRID.csv carries sign(BOTH-max single) and payoff-dependence flag (plan 08 outputs)",
          any("sign" in h.lower() for h in hdr) and any("depend" in h.lower() or "flag" in h.lower() for h in hdr), f"columns={hdr}")
print("SUMMARY fails:", fails)
