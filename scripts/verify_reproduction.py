"""Compare a reproduction run with the recorded outputs in outputs/main_R40000. Exit 1 on any mismatch."""
import argparse, csv, hashlib, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "outputs" / "main_R40000"
B_FILES = ["REGIME_B_GRID.csv", "REGIME_B_NAMED_CASES.csv", "REGIME_B_M_REGION.csv", "REGIME_B_NAMED_CHOICES.csv"]
A_FILES = ["REGIME_A_ARM_MEANS.csv", "REGIME_A_CONTRASTS.csv"]
META_KEYS = ["kind", "R", "chunk_size", "cells", "config_sha256", "git_dirty_paths"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_config(out):
    cfg = ROOT / "configs" / "RUN_CONFIG_R1_FROZEN.json"
    ref = (ROOT / "configs" / "RUN_CONFIG_R1_FROZEN.sha256").read_text().strip()
    return [("config_sha256", ref, sha(cfg))]


def check_regime_B(out):
    return [(f, sha(REF / f), sha(out / "regime_B" / f)) for f in B_FILES]


def check_regime_A(out):
    rows = [(f, sha(REF / f), sha(out / "summary" / f)) for f in A_FILES]
    m0 = json.loads((REF / "RUN_META.json").read_text())
    m1 = json.loads((out / "main" / "RUN_META.json").read_text())
    rows += [(f"RUN_META.{k}", json.dumps(m0[k]), json.dumps(m1[k])) for k in META_KEYS]
    c0 = {c["cell_index"]: c["sha256"] for c in m0["cells_detail"]}
    c1 = {c["cell_index"]: c["sha256"] for c in m1["cells_detail"]}
    rows.append(("n_cells", "72", str(len(c1))))
    for i in sorted(c0):
        p = out / "main" / f"cell_{i:02d}.npz"
        rows.append((f"cell_{i:02d}.npz", c0[i], sha(p) if p.exists() else "MISSING"))
        rows.append((f"RUN_META.cells_detail[{i}].sha256", c0[i], c1.get(i, "MISSING")))
    return rows


def norm(line):
    line = re.sub(r"commit `[0-9a-f]*`", "commit `*`", line)
    line = re.sub(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", "*", line)
    return re.sub(r"\(\d+ s, \d+ workers\)", "(* s, * workers)", line)


def check_report(out):
    a = (REF / "RESULTS_REPORT.md").read_text().splitlines()
    b = (out / "RESULTS_REPORT.md").read_text().splitlines()
    rows = [("report_n_lines", str(len(a)), str(len(b)))]
    cfg = (ROOT / "configs" / "RUN_CONFIG_R1_FROZEN.sha256").read_text().strip()
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x.startswith("Run kind `main`"):
            # run metadata line: only commit, timestamps, wall time and worker count may differ
            ok = norm(x) == norm(y) and cfg in y and "R = 40000," in y and "dirty paths []" in y
            rows.append((f"report_line_{i}_metadata", "ok", "ok" if ok else y))
        elif x != y:
            rows.append((f"report_line_{i}", x, y))
    rows.append(("report_lines_compared", str(len(a)), str(len(b))))
    return rows


STAGES = {"config": check_config, "regime_B": check_regime_B, "regime_A": check_regime_A, "report": check_report}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = STAGES[a.stage](out)
    bad = [r for r in rows if r[1] != r[2]]
    with (out / f"VERIFY_{a.stage}.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "reference", "reproduced", "match"])
        w.writerows([(*r, r[1] == r[2]) for r in rows])
    print(f"{a.stage}: {len(rows) - len(bad)}/{len(rows)} match")
    for r in bad:
        print("MISMATCH", r)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
