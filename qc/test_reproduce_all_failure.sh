#!/usr/bin/env bash
# Failure-injection test for scripts/reproduce_all.sh: each injected failure must make the whole
# runner exit non-zero, never print "REPRODUCTION PASS", and name the failing step.
# Optional: COMPLETED_OUT=<finished reproduction dir> also checks that verify_reproduction.py
# rejects tampered Regime A tables and a tampered report.
set -uo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
fails=0
fresh() { rm -rf "$WORK/r"; mkdir "$WORK/r"; (cd "$SRC" && tar --exclude=./results --exclude=./.git --exclude=./.venv --exclude=__pycache__ --exclude=.pytest_cache -cf - .) | tar -xf - -C "$WORK/r"; }
expect_fail() {  # name, expected step
  (cd "$WORK/r" && PYTHON="$PY" REPRO_OUT=results/repro ./scripts/reproduce_all.sh >"$WORK/out.txt" 2>"$WORK/err.txt"); rc=$?
  if [ $rc -ne 0 ] && ! grep -q "REPRODUCTION PASS" "$WORK/out.txt" && grep -q "REPRODUCTION FAIL (exit .*) at step: $2\$" "$WORK/err.txt"; then
    echo "OK   $1 -> exit $rc at step $2"
  else
    echo "FAIL $1 -> exit $rc; stderr tail: $(tail -1 "$WORK/err.txt")"; fails=$((fails+1))
  fi
}
fresh; mkdir -p "$WORK/r/results/repro"; expect_fail stale_output_dir start
fresh; echo ' ' >> "$WORK/r/configs/RUN_CONFIG_R1_FROZEN.json"; expect_fail tampered_config config
fresh; printf 'def test_injected():\n    assert False\n' > "$WORK/r/tests/test_injected_failure.py"; expect_fail failing_test tests
fresh; echo 'raise SystemExit(3)' > "$WORK/r/scripts/run_regime_B.py"; expect_fail regime_B_crash regime_B
fresh; echo 'x,y' >> "$WORK/r/outputs/main_R40000/REGIME_B_NAMED_CASES.csv"; expect_fail regime_B_mismatch verify_B
fresh; echo 'raise SystemExit(4)' > "$WORK/r/scripts/run_regime_A.py"; expect_fail regime_A_crash regime_A
if [ -n "${COMPLETED_OUT:-}" ]; then
  for t in summary/REGIME_A_CONTRASTS.csv:regime_A RESULTS_REPORT.md:report main/cell_05.npz:regime_A; do
    f="${t%%:*}"; st="${t##*:}"; rm -rf "$WORK/c"; cp -r "$COMPLETED_OUT" "$WORK/c"; echo "tamper" >> "$WORK/c/$f"
    if (cd "$SRC" && "$PY" scripts/verify_reproduction.py "$st" --out "$WORK/c" >/dev/null); then echo "FAIL tampered $f accepted"; fails=$((fails+1)); else echo "OK   tampered $f rejected ($st)"; fi
  done
  rm -rf "$WORK/c"; cp -r "$COMPLETED_OUT" "$WORK/c"
  sed -i '3s/This is not a submission judgement\./This is a submission judgement./' "$WORK/c/RESULTS_REPORT.md"
  if (cd "$SRC" && "$PY" scripts/verify_reproduction.py report --out "$WORK/c" >/dev/null); then echo "FAIL changed report caveat accepted"; fails=$((fails+1)); else echo "OK   changed report caveat rejected (report)"; fi
fi
echo "failure-injection: $fails failing checks"
exit $(( fails > 0 ))
