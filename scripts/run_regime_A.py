"""Regime A Monte Carlo under the frozen config. Writes one .npz of per-replicate estimands per cell."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tatsuki_r1 import config, model  # noqa: E402


def run_cell(args):
    cell, R, chunk, seed, outdir = args
    t0 = time.time()
    parts = [model.simulate_chunk(cell, chunk, seed, cell["cell_index"], j) for j in range(R // chunk)]
    arrays = {f"{arm}__{e}": np.concatenate([p[arm][e] for p in parts])
              for arm in model.ARMS for e in model.ESTIMANDS}
    path = Path(outdir) / f"cell_{cell['cell_index']:02d}.npz"
    np.savez_compressed(path, **arrays)
    return cell["cell_index"], time.time() - t0, hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default="all", help="comma list of cell indices (technical check only)")
    ap.add_argument("--R", type=int, default=None, help="override R (technical check only; never for the main run)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    cfg = config.load_frozen()
    A = cfg["regime_A"]
    R = a.R or A["R"]
    chunk = min(A["chunk_size"], R)
    assert R % chunk == 0
    cells = config.cells(cfg)
    if a.cells != "all":
        keep = {int(i) for i in a.cells.split(",")}
        cells = [c for c in cells if c["cell_index"] in keep]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    meta = {"kind": "main" if (a.R is None and a.cells == "all") else "technical_check",
            "R": R, "chunk_size": chunk, "cells": [c["cell_index"] for c in cells],
            "config_sha256": config.DEFAULT.with_suffix(".sha256").read_text().strip(),
            "git_commit": commit, "git_dirty_paths": dirty.splitlines(),
            "python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
            "workers": a.workers, "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    jobs = [(c, R, chunk, A["master_seed"], str(out)) for c in cells]
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = sorted(pool.imap_unordered(run_cell, jobs))
    meta["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta["wall_seconds"] = time.time() - t0
    meta["cells_detail"] = [{"cell_index": i, "seconds": s, "sha256": h} for i, s, h in res]
    (out / "RUN_META.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("kind", "R", "wall_seconds")}))


if __name__ == "__main__":
    main()
