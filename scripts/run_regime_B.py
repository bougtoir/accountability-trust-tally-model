"""Regime B analytic tables (no Monte Carlo): full grid, named cases with payoff-dependence flags."""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tatsuki_r1 import theory  # noqa: E402
from tatsuki_r1.model import ARMS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = theory.grid_rows()
    with (out / "REGIME_B_GRID.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    named = []
    for n, case in theory.named_cases().items():
        t = theory.case_table(case)
        for pf in ("smooth", "indicator"):
            named.append({"case": n, "d0": case["d0"], "beta": case["beta"], "payoff": pf,
                          **{f"Delta_{a}": round(t[pf][a], 6) for a in ARMS},
                          "sign_BOTH_minus_best_single": t["sign_both_minus_best_single"][pf],
                          "payoff_dependent_BOTH_vs_single": t["payoff_dependent"],
                          "arms_with_payoff_dependent_sign": ";".join(a for a in ARMS if t["arm_sign_differs"][a]) or "none"})
    with (out / "REGIME_B_NAMED_CASES.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(named[0]))
        w.writeheader()
        w.writerows(named)
    region = theory.m_region_summary(rows)
    choices = theory.named_choice_rows()
    for fname, tab in (("REGIME_B_M_REGION.csv", region), ("REGIME_B_NAMED_CHOICES.csv", choices)):
        with (out / fname).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(tab[0]))
            w.writeheader()
            w.writerows(tab)
    print(len(rows), "grid rows;", len(named), "named-case rows;", len(region), "region rows;", len(choices), "named-choice rows;",
          sum(r["choice_payoff_dependent"] for r in rows), "grid rows with payoff-dependent choice")


if __name__ == "__main__":
    main()
