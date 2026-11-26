"""Frozen run configuration: loader with SHA-256 check, and the 72-cell grid."""
import hashlib
import itertools
import json
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
DEFAULT = CONFIG_DIR / "RUN_CONFIG_R1_FROZEN.json"


def load_frozen(path=None):
    path = Path(path) if path else DEFAULT
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = path.with_suffix(".sha256").read_text().strip()
    if digest != expected:
        raise RuntimeError(f"frozen config hash mismatch: {digest} != {expected}")
    return json.loads(path.read_text())


def cells(cfg):
    A = cfg["regime_A"]
    order = A["grid_order"]
    out = []
    for i, values in enumerate(itertools.product(*(A["grid"][k] for k in order))):
        c = dict(A["fixed"])
        c.update(zip(order, values))
        c["cell_index"] = i
        out.append(c)
    return out
