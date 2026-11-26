#!/usr/bin/env bash
# Full reproduction: config hash, tests, hand examples, mutation check, Regime B, Regime A,
# summary tables, report, and comparison with outputs/main_R40000. Exits non-zero at the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
OUT="${REPRO_OUT:-results/repro}"
WORKERS="${WORKERS:-2}"
trap 'rc=$?; [ $rc -ne 0 ] && echo "REPRODUCTION FAIL (exit $rc) at step: ${STEP:-start}" >&2' EXIT
step() { STEP="$1"; echo "== [$(date -u +%FT%TZ)] $1"; }

if [ -e "$OUT" ]; then echo "output directory $OUT already exists; refusing to reuse stale results" >&2; exit 2; fi
step config;     "$PY" scripts/verify_reproduction.py config --out "$OUT"
step tests;      "$PY" -m pytest -q tests
step hand;       "$PY" scripts/reproduce_hand_examples.py
step mutation;   "$PY" qc/mutation_check.py
step regime_B;   "$PY" scripts/run_regime_B.py --out "$OUT/regime_B"
step verify_B;   "$PY" scripts/verify_reproduction.py regime_B --out "$OUT"
step regime_A;   "$PY" scripts/run_regime_A.py --out "$OUT/main" --workers "$WORKERS"
step analyze_A;  "$PY" scripts/analyze_regime_A.py --run "$OUT/main" --out "$OUT/summary"
step report;     "$PY" scripts/make_results_report.py --summary "$OUT/summary" --regime_B "$OUT/regime_B" --meta "$OUT/main/RUN_META.json" --out "$OUT/RESULTS_REPORT.md"
step verify_A;   "$PY" scripts/verify_reproduction.py regime_A --out "$OUT"
step verify_report; "$PY" scripts/verify_reproduction.py report --out "$OUT"
step tracked_files_unchanged
if git rev-parse --git-dir >/dev/null 2>&1; then git diff --exit-code --stat -- . ; fi
STEP=done
echo "REPRODUCTION PASS"
