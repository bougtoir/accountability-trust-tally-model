# accountability-trust-tally-model (TATSUKI-R 1.0)

Code, frozen configuration, recorded outputs and QC for a minimal person-level model of electoral accountability. In this model, an elected politician's official pledge-fulfilment record `S` (0-1) can act through two channels at the next election:

- **TRUST**: voter utility `U0 + beta_trust * (TRUST - 1)`, with `TRUST = S`. Abstention utility is fixed.
- **TAU**: effective tally `W = tau * V`, with `tau = S`. It is applied once, to the next election only, and never enters utility.

Unassessed candidates (newcomers, re-entrants) have `TRUST = tau = 1` as an institutional default and `assessed = 0`; this default is not an observation of `S = 1`. Only the previous winner is assessed, once. Politicians are individuals; the model has no parties, government/opposition status or separate confidence register. Four arms share common random numbers: `BASE (0,0)`, `TRUST_ONLY (1,0)`, `TAU_ONLY (0,1)`, `BOTH (1,1)`.

## Two separate results (never pooled)

- **Regime A, exogenous fulfilment (Monte Carlo).** `S ~ F` per person, with persistence `rho`. Grid: `F` in {Beta(1,1), Beta(2,4), Beta(4,2)} x `rho` in {0, 0.5, 0.9} x `beta_trust` in {0, 0.5, 1, 2} x `p_return` in {1.0, 0.7}, giving 72 cells. Each cell has R = 40,000 replications of K = 30 elections, P = 3 candidates and N = 10,000 voters. `rho = 0` is a structural-null condition. The outputs are arm means and arm-BASE / interaction contrasts with Holm-adjusted p-values.
- **Regime B, conditional pledge choice (analytic, no Monte Carlo).** A politician chooses a feasible pledge M or an over-promise O if and only if `-B + delta*p_next*Delta_A >= 0`. Two payoff definitions are reported side by side: the smooth effective-tally share `L(x)` and the win/loss indicator. Expected payoff is `E[pi(S)]`, not `pi(E[S])`. Counterexamples C1, C2, C3 and P6, and every key whose choice depends on the payoff definition, are kept in the output.

## Frozen configuration

`configs/RUN_CONFIG_R1_FROZEN.json` was frozen before implementation and before any outcome was seen. Its SHA-256 is in `configs/RUN_CONFIG_R1_FROZEN.sha256` (`764be8f8...f01e`), and the code refuses to load a config whose hash does not match. The master seed is 20261126. Keyed random streams make the results independent of worker count.

## Reproduce

Requires Python 3.10. The recorded versions are in `requirements.txt` (full freeze: `requirements-lock.txt`).

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
PYTHON=python WORKERS=2 ./scripts/reproduce_all.sh   # about 12 min on 2 cores; writes results/repro/
./qc/test_reproduce_all_failure.sh                   # optional: failure-injection test of the runner
```

`reproduce_all.sh` runs these steps in order and stops with a non-zero exit at the first failure:

1. checks the config hash;
2. runs the tests (`tests/`, contract tests F01-F27 plus additions);
3. reproduces the hand examples;
4. runs the mutation check;
5. runs Regime B;
6. runs the full Regime A main run;
7. builds the summary tables;
8. generates the report;
9. compares everything with `outputs/main_R40000` (`scripts/verify_reproduction.py`).

It prints `REPRODUCTION PASS` only when every step succeeds. The per-cell `.npz` files must match the SHA-256 values in `outputs/main_R40000/RUN_META.json`. The tables must be byte-identical. The report may differ only in its run-metadata line (commit and timestamps).

## Outputs (`outputs/main_R40000/`)

- `REGIME_A_ARM_MEANS.csv`, `REGIME_A_CONTRASTS.csv`: Regime A arm means and contrasts (1,728 rows).
- `REGIME_B_GRID.csv`, `REGIME_B_NAMED_CASES.csv`, `REGIME_B_M_REGION.csv`, `REGIME_B_NAMED_CHOICES.csv`: Regime B tables.
- `RESULTS_REPORT.md`: report generated from these tables by `scripts/make_results_report.py`.
- `RUN_META.json`: run metadata and per-cell SHA-256 values.
- `SHA256SUMS.txt`, `RAW_ARCHIVE_SHA256.txt`: checksums.

The raw per-cell `.npz` files (about 257 MB) are not distributed. They are regenerated bit-for-bit by step 6.

QC records are in `qc/`: the pre-implementation failing-test log, hand examples, mutation results, the technical check, and both rounds of the independent semantic code audit with responses.

## Limitations

- This is a stylised simulation and conditional theory. It is not calibrated to, or validated against, observed elections.
- The smooth effective-tally share is an analytic proxy. It is not a politician's actual electoral outcome.
- Regime B is a conditional pledge-choice result. It does not show general incentive compatibility, strategy-proofness, manipulation resistance, honesty improvement or welfare improvement.
- BOTH is not always stronger than a single channel. In Regime A the interaction is never positive, and in Regime B several conclusions depend on the payoff definition.
- With independent and identically distributed `S` (`rho = 0`), no arm can change the expected record of winners.
- The TAU channel lowers the weight of votes cast for assessed incumbents. Its distributive consequences are reported but not evaluated normatively.
