"""Summaries for regime A: arm means and contrasts (arm - BASE, interaction) with Holm per (estimand, cell)."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tatsuki_r1 import analysis, config, model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run = Path(a.run)
    meta = json.loads((run / "RUN_META.json").read_text())
    cfg = config.load_frozen()
    assert meta["config_sha256"] == config.DEFAULT.with_suffix(".sha256").read_text().strip()
    bounds = cfg["regime_A"]["precision_bound"]
    cells = {c["cell_index"]: c for c in config.cells(cfg)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = ["cell_index", "F", "rho", "beta_trust", "p_return"]
    rows, means = [], []
    for i in meta["cells"]:
        z = np.load(run / f"cell_{i:02d}.npz")
        c = cells[i]
        base = {k: (f"Beta({c['F'][0]:g},{c['F'][1]:g})" if k == "F" else c[k]) for k in keys}
        for e in model.ESTIMANDS:
            Y = {arm: z[f"{arm}__{e}"] for arm in model.ARMS}
            for arm in model.ARMS:
                v = Y[arm][np.isfinite(Y[arm])]
                means.append({**base, "estimand": e, "arm": arm, "n": v.size, "mean": v.mean(),
                              "sd": v.std(ddof=1)})
            for name, r in analysis.contrasts(Y).items():
                bound = bounds["interaction_se_max"] if name == "INTERACTION" else bounds["arm_minus_base_se_max"]
                role = ("structural_null_check" if (e == "mean_S_winner" and c["rho"] == 0.0)
                        else "primary" if e == "mean_S_winner" else "mechanism_or_secondary")
                rows.append({**base, "estimand": e, "role": role, "contrast": name, **r,
                             "se_bound": bound, "se_pop": r["se_pop"], "se_within_bound": r["se_pop"] <= bound})
    for name, data in (("REGIME_A_CONTRASTS.csv", rows), ("REGIME_A_ARM_MEANS.csv", means)):
        with (out / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(len(rows), "contrast rows;", sum(not r["se_within_bound"] for r in rows), "outside SE bound")


if __name__ == "__main__":
    main()
