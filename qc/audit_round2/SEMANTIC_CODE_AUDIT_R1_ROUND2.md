# SEMANTIC_CODE_AUDIT_R1_ROUND2 — TATSUKI-R 1.0 independent semantic audit, round 2

## 1. Audited object

| item | value |
|---|---|
| repository / branch | `bougtoir/wip` / `devin/1795687760-tatsuki-r1-impl` |
| commit audited | `fdc7de24164d9e511cea8e74ad39c338b4214d5a` (round 1 was `17487d7`; new commits `9f4daf0` F1/F2, `fdc7de2` F3–F7) |
| implementer response | `tatsuki_r1/qc/AUDIT_RESPONSE_ROUND1.md` |
| `RUN_CONFIG_R1_FROZEN.json` SHA-256 | `764be8f870c505c096b065e38da4d0fa2cf92befb1d28c6d173590071e93f01e` = `.sha256`; `configs/` byte-identical to `17487d7` |
| files changed in code | `theory.py` (+30), `analysis.py` (+1 line `se_pop`), `scripts/run_regime_B.py`, `scripts/analyze_regime_A.py` (1 line), tests, `qc/mutation_check.py`. **`model.py`, `config.py`, `run_regime_A.py` unchanged.** |
| constraints | no main run, no all-cell `--R`; detached read-only worktree; no edits or pushes to branch, PR or config |

Runs (logs attached):

| run | result |
|---|---|
| `pytest -v tests` | 35 passed |
| `reproduce_hand_examples.py` | 118 values, 0 mismatches; byte-identical to checked-in CSV |
| `qc/mutation_check.py` | 33 KILLED, 0 SURVIVED; output identical to checked-in `qc/MUTATION_RESULTS.csv` |
| `run_regime_B.py` | 9000 grid rows, 10 named-case rows, 600 M-region rows, 24 named-choice rows, 894 grid rows with payoff-dependent choice |
| `audit_independent_checks.py` (unchanged from round 1) | 46 PASS, 0 FAIL |
| `audit_regimeB_choice_dependence.py` (round-2 checks appended) | new column agrees with auditor recomputation on all 4500 keys; **0** payoff-dependent choices without a flag; Δ and choice of all 9000 rows agree with auditor closed form |
| `audit_extra_mutants.py` (17 round-1 mutants + 9 new mutants on fix code) | 24 KILLED, **2 SURVIVED** (both new outputs, see R2-1, R2-2) |
| `audit_round2_new_outputs.py` (new) | `REGIME_B_M_REGION.csv` 600/600 rows equal auditor counts; `REGIME_B_NAMED_CHOICES.csv` 24/24 Δ, choice and flag equal auditor closed form; 05 P5 statements reproduced |
| technical regime A `--cells 0,7,40,71 --R 2000` + analysis | npz arrays and arm means identical to the round-1 run at `17487d7`; contrast columns identical except the new `se_pop`; `se_within_bound == (se_pop ≤ bound)` in all 96 rows |

Mutant patterns: none of the 17 round-1 patterns needed adapting (each still occurs exactly once in the new code).

## 2. Verification of round-1 findings

| # | round-1 finding | fix (code location) | verdict | evidence |
|---|---|---|---|---|
| 1 (MAJOR) | payoff-dependent M/O choices unflagged | `theory.grid_rows`: `choice_payoff_dependent = choose(B,dp,Δ_smooth) != choose(B,dp,Δ_indicator)`; `m_region_summary` → `REGIME_B_M_REGION.csv`; `test_F27_choice_level_payoff_dependence` | **RESOLVED** | Column True on 894 rows = 447 keys × 2 payoffs = exactly the auditor's set; 0 keys unflagged (was 76). Round-1 failing state `det_1.0_0.4, d0=0, β=0, TAU_ONLY, B=0.2, δp=0.5` now `choice_payoff_dependent=True` on both rows. Original 13 columns byte-identical to round 1. Frozen `payoff_dependence_flag` text kept; broader dependence is reported in added columns, which meets 02.11 without changing the config. Mutants killed: flag constant False, flag comparing smooth with smooth, region dependence count 0. |
| 2 (MINOR) | named-case choice claims not in outputs | `NAMED_CHOICE_POINTS`, `named_choice_rows` → `REGIME_B_NAMED_CHOICES.csv`; `test_F18_named_choice_points_match_contract_05` | RESOLVED | C1 B=0.15 (O,M,M), C1 B=0.20 (O,O,M), C2 B=0.15 (M,M,O) under smooth, as 05 P5. Indicator choices also given with a per-row flag (C1 TAU/BOTH and C2 TRUST flagged, matching auditor). Flag column itself untested (R2-2). |
| 3 (MINOR) | SE/CI/p/interaction sign not pinned | `test_F26_contrast_inference_pinned` | RESOLVED | Exact SE sd/√n, CI z=1.959964, two-sided p, interaction sign (−1 for a TRUST-only shift) checked. All 4 round-1 mutants killed. |
| 4 (MINOR) | estimands untested; F13 ρ>0 vacuous | `test_estimands_match_reference_loop`; F13 extended | RESOLVED | Loop reference over k=2..K for all 6 estimands with non-degenerate guards (reversal>0, share in (0,1), re-election<1); all 6 round-1 estimand mutants killed. F13 ρ>0 now checks no party-like keys and finite results; still a lint-style check, which is what 09 F13 asks ("run without any party data"). |
| 5 (MINOR) | turnover / valence CRN untested | `test_F11_turnover_probabilities`, `test_F12_valence_and_score_keyed_by_person` | RESOLVED | P(stay)=p_return; P(re-entry \| vacancy, pool non-empty)=p_reentry for 0 and 0.3; valence equals regenerated person-indexed stream. 3 round-1 mutants killed. |
| 6 (MINOR) | SE bound vs ddof=1 | `analysis.contrasts` adds `se_pop` (ddof=0); `analyze_regime_A.py` compares `se_pop` with bound | RESOLVED | Worst case ±1 half/half, n=40 000: `se_pop`=0.005 ≤ bound < `se`=0.0050000625 (tested). CI and p still use ddof=1 `se` (mutant `ci_uses_se_pop` killed). On the technical run no row changed `se_within_bound`. |
| 7a, 7b | empty re-entry pool; E-S3 denominator | declared in `qc/AUDIT_RESPONSE_ROUND1.md` | RESOLVED (declared) | Rules declared; behaviour unchanged (model.py untouched) and matches the declaration (auditor: re-entry never with empty pool; E-S3 NaN only when no incumbent runs, dropped for E-S3 only via `n_dropped`). Recommendation: repeat both rules in the results documentation when results are written. |

Regime A semantics: unchanged. `model.py`, `config.py` and `run_regime_A.py` have no diff; technical-run raw arrays and arm means are identical to round 1; the only regime-A analysis change is the added `se_pop` column and the bound test using it.

## 3. Re-check of code touched by the fixes

| item | verdict | evidence |
|---|---|---|
| `choice_payoff_dependent` semantics | MATCH | same value on smooth and indicator rows of a key; uses the frozen tie rule (D ≥ 0 → M) for both payoffs. |
| `m_region_summary` | MATCH | 600 rows (5 pledges × 3 d₀ × 5 β × 4 arms × 2 payoffs), `n_keys`=15, `n_M` and `n_choice_payoff_dependent` equal auditor counts. Counts are per payoff, so smooth and indicator M-regions are reported separately, not pooled. |
| `named_choice_rows` | MATCH | values outside the frozen grid labelled as contract statements; uses `case_table` of the frozen named cases; no new config value. |
| `se_pop` | MATCH | ddof=0, used only for the plan-08 bound. |
| regime separation | MATCH | new code is in `theory.py` / `run_regime_B.py` only; no regime-A import. |
| new tests are non-vacuous | MATCH except two outputs | 24 of 26 auditor mutants killed; survivors below. |

## 4. Findings (round 2)

R2-1. **MINOR — `n_M` in `REGIME_B_M_REGION.csv` is not tested.** Mutant `a["n_M"] += r["choice"] == "O"` (counts O instead of M) passes all 35 tests. Failing state: row `det_1.0_0.4, d0=-1, β=0, BASE, smooth` would report `n_M=12` instead of 3. Current code is correct (600/600 rows match the auditor's count). Fix: in `test_F27_choice_level_payoff_dependence`, also assert `n_M` equals the count of `choice == "M"`.

R2-2. **MINOR — `choice_payoff_dependent` in `REGIME_B_NAMED_CHOICES.csv` is not tested.** Mutant setting it to constant False passes all tests. Failing state: `C1, B=0.15, TAU_ONLY` (smooth M, indicator O) would read `False`, hiding a payoff dependence. Current code is correct (24/24 rows match). Fix: in `test_F18_named_choice_points_match_contract_05`, assert the flag equals smooth choice ≠ indicator choice.

No BLOCKER or MAJOR finding. No new MISMATCH in code behaviour.

## 5. Overall verdict

**PASS** — all seven round-1 findings are resolved. The fixes are correct and leave regime-A semantics unchanged. The two remaining findings are MINOR test gaps on outputs added in this round; the code itself is correct.

## 6. Attached evidence

- Scripts: `audit_independent_checks.py`, `audit_extra_mutants.py` (round-2 mutants appended), `audit_regimeB_choice_dependence.py` (round-2 checks appended), `audit_round2_new_outputs.py`
- Logs: `log_pytest_fdc7de2.txt`, `log_hand_examples_fdc7de2.txt`, `log_mutation_check_fdc7de2.txt`, `log_regime_B_fdc7de2.txt`, `log_independent_checks_fdc7de2.txt`, `log_regimeB_choice_dependence_fdc7de2.txt`, `log_extra_mutants_fdc7de2.txt`, `log_round2_new_outputs_fdc7de2.txt`, `log_techA_run_fdc7de2.txt`, `log_techA_compare_fdc7de2.txt`
- Regenerated outputs: `REGIME_B_GRID.csv`, `REGIME_B_NAMED_CASES.csv`, `REGIME_B_M_REGION.csv`, `REGIME_B_NAMED_CHOICES.csv`, `REGIME_A_CONTRASTS_technical_R2000_fdc7de2.csv` (technical only)
