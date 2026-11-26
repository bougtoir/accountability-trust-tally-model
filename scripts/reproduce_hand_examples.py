"""Step 4: reproduce every hand-calculated value of contract 03 and 05 with the implementation."""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tatsuki_r1 import model, theory  # noqa: E402

ARMS = tuple(model.ARMS)
rows = []


def add(source, item, documented, computed, tol):
    rows.append({"source": source, "item": item, "documented": documented, "computed": round(float(computed), 6),
                 "tolerance": tol, "match": abs(float(computed) - documented) <= tol})


def two(s, at, au, beta=1.0, U0=((0.0, 0.0),), n_g=(1.0,), u_abs=0.0):
    trust, tau = model.trust_tau(np.array([True, False]), np.array([s, np.nan]), au)
    return model.election(np.array(U0), np.array(n_g), 1000, trust, tau, np.array([0, 1]), at, beta, u_abs)


for arm, doc_V, doc_W in (("BASE", (333.3, 333.3), (333.3, 333.3)), ("TRUST_ONLY", (215.3, 392.3), (215.3, 392.3)),
                          ("TAU_ONLY", (333.3, 333.3), (133.3, 333.3)), ("BOTH", (215.3, 392.3), (86.1, 392.3))):
    at, au = model.ARMS[arm]
    o = two(0.4, at, au)
    for j, who in enumerate(("j", "r")):
        add("03 s3", f"{arm} V_{who}", doc_V[j], o["V"][j], 0.05)
        add("03 s3", f"{arm} W_{who}", doc_W[j], o["W"][j], 0.05)
    add("03 s3", f"{arm} winner is r (pid 1){' (tie -> lower ID 0)' if arm == 'BASE' else ''}",
        0 if arm == "BASE" else 1, o["winner_pid"], 0)
add("03 s3", "BASE turnout share", 0.667, two(0.4, 0, 0)["turnout"] / 1000, 5e-4)
add("03 s3", "TRUST_ONLY turnout share", 0.608, two(0.4, 1, 0)["turnout"] / 1000, 5e-4)
o = two(0.5, 1, 0, beta=2.0, U0=((1.0, 0.0), (0.0, 1.5)), n_g=(0.5, 0.5))
add("03 s4", "normalised V_j", 198.1, o["V"][0], 0.05)
add("03 s4", "normalised V_r", 549.7, o["V"][1], 0.05)
add("03 s4", "normalised turnout share", 0.748, o["turnout"] / 1000, 5e-4)
U = np.array([[1.0, 0.0], [0.0, 1.5]]) + 2.0 * np.array([0.5, 1.0])
P, Pa = model.choice_probs(U, np.ones(2), 0, 0.0, 0.0)
add("03 s4", "unnormalised turnout share (rejected form)", 0.955, (0.5 * P.sum(-1)).sum(), 5e-4)

for name, xs in (("C1", {0.9: (-0.1, -0.1054, -0.2054), 0.4: (-0.6, -0.9163, -1.5163)}),
                 ("C2", {0.5: (-1.2, 0.1069, -1.8931), 0.1: (-2.8, -1.5026, -5.1026)}),
                 ("C3", {0.8: (0.1, 0.0769, -0.1231), 0.5: (-0.2, -0.3931, -0.8931)})):
    c = theory.named_cases()[name]
    for s, vals in xs.items():
        for arm, v in zip(ARMS[1:], vals):
            at, au = model.ARMS[arm]
            add("05 P5", f"{name} x_{arm}({s})", v, theory.x_A(s, c["d0"], c["beta"], at, au), 5e-5)
for s, vals in ((0.9, (0.4750, 0.4737, 0.4488)), (0.4, (0.3543, 0.2857, 0.1800))):
    for arm, v in zip(ARMS[1:], vals):
        at, au = model.ARMS[arm]
        add("05 P5", f"C1 L(x_{arm}({s}))", v, theory.payoff_smooth(theory.x_A(s, 0.0, 1.0, at, au)), 5e-5)
for s, vals in ((0.5, (0.2315, 0.5267, 0.1309)), (0.1, (0.0573, 0.1820, 0.0060))):
    for arm, v in zip(ARMS[1:], vals):
        at, au = model.ARMS[arm]
        add("05 P5", f"C2 L(x_{arm}({s}))", v, theory.payoff_smooth(theory.x_A(s, 0.8, 4.0, at, au)), 5e-5)

P9 = {"C1": ((0.1207, 0.1880, 0.2688), (0, 0, 0)), "C2": ((0.1742, 0.3446, 0.1248), (0, 1, 0)),
      "C3": ((0.0748, 0.1162, 0.1788), (1, 1, 0)), "P6_d0_0": ((-0.0069, 0.0833, -0.0173), (-0.25, -0.25, -0.25)),
      "P6_d0_0.3": ((-0.0030, 0.1157, 0.0032), (-0.5, -0.5, -0.5))}
FLAG = {"C1": 1, "C2": 0, "C3": 1, "P6_d0_0": 1, "P6_d0_0.3": 1}
for name, (sm, ind) in P9.items():
    t = theory.case_table(theory.named_cases()[name])
    for pf, vals in (("smooth", sm), ("indicator", ind)):
        add("05 P9", f"{name} {pf} Delta_BASE", 0.0, t[pf]["BASE"], 0)
        for arm, v in zip(ARMS[1:], vals):
            add("05 P9", f"{name} {pf} Delta_{arm}", v, t[pf][arm], 5e-5 if pf == "smooth" else 0)
    add("05 P9", f"{name} payoff-dependence flag (BOTH vs best single)", FLAG[name], t["payoff_dependent"], 0)

p6 = theory.named_cases()["P6_d0_0"]
for arm, (eM, eO) in zip(ARMS, ((0.5, 0.5), (0.3775, 0.3845), (0.3333, 0.25), (0.2327, 0.25))):
    add("05 P6", f"E pi(M) {arm}", eM, theory.expected_payoff(p6["dist_M"], arm, 0.0, 1.0, "smooth"), 5e-5)
    add("05 P6", f"E pi(O) {arm}", eO, theory.expected_payoff(p6["dist_O"], arm, 0.0, 1.0, "smooth"), 5e-5)

choices = [("C1", 0.15, {"TRUST_ONLY": "O", "TAU_ONLY": "M", "BOTH": "M"}),
           ("C1", 0.20, {"TRUST_ONLY": "O", "TAU_ONLY": "O", "BOTH": "M"}),
           ("C2", 0.15, {"TRUST_ONLY": "M", "TAU_ONLY": "M", "BOTH": "O"})]
for name, B, exp in choices:
    t = theory.case_table(theory.named_cases()[name])
    for arm, ch in exp.items():
        add("05 P5", f"{name} B={B} dp=1 smooth choice {arm} is M", int(ch == "M"),
            int(theory.choose(B, 1.0, t["smooth"][arm]) == "M"), 0)

out = ROOT / "qc" / "HAND_EXAMPLES_REPRODUCED.csv"
with out.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
bad = [r for r in rows if not r["match"]]
print(len(rows), "values;", len(bad), "mismatches")
for r in bad:
    print(r)
sys.exit(1 if bad else 0)
