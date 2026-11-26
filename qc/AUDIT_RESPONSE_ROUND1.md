# Response to the independent Semantic Code Audit, round 1

The auditor's report is `qc/audit_round1/SEMANTIC_CODE_AUDIT_R1.md`. It was written in a separate session at commit 17487d7, and the verdict was **FAIL**: one MAJOR finding and six MINOR findings. The auditor's scripts and logs are stored next to the report.

No frozen-config value has changed. `RUN_CONFIG_R1_FROZEN.json` keeps SHA-256 764be8f8…f01e, and its `payoff_dependence_flag` text is kept verbatim. The added columns below report the broader dependence that contract 02.11 requires.

| # | severity | response |
|---|---|---|
| 1 | MAJOR | `grid_rows` gains `choice_payoff_dependent`, which is True when the smooth and indicator payoffs choose differently for the same key. `REGIME_B_M_REGION.csv` gives, per pledge pair, d0, β, arm and payoff, the number of (B, δp_next) keys that choose M and the number that are payoff-dependent. Test `test_F27_choice_level_payoff_dependence` covers the auditor's failing state (det_1.0_0.4, d0=0, β=0, TAU_ONLY, B=0.2, δp=0.5). |
| 2 | MINOR | `REGIME_B_NAMED_CHOICES.csv` gives the choices stated in 05 P5 (C1 at B=0.15 and 0.20; C2 at B=0.15; δp_next=1) for both payoffs. These are contract statements, not grid values. Covered by `test_F18_named_choice_points_match_contract_05`. |
| 3 | MINOR | `test_F26_contrast_inference_pinned` fixes the SE (sd/√n), the 95% interval with z=1.95996, the two-sided p, and the sign of the interaction. |
| 4 | MINOR | `test_estimands_match_reference_loop` recomputes all six estimands with an explicit loop over k=2..K. The ρ>0 half of F13 now checks that no party-like keys appear and that results are finite. |
| 5 | MINOR | `test_F11_turnover_probabilities` checks P(stay)=p_return and P(re-entry \| vacancy, non-empty pool)=p_reentry for p_reentry ∈ {0, 0.3}. `test_F12_valence_and_score_keyed_by_person` checks valence against a regenerated person-indexed stream. |
| 6 | MINOR | `contrasts` also returns `se_pop` (ddof=0). The plan-08 bound (population SD ≤ 1, so SE ≤ 1/√R) is checked against `se_pop`. The ddof=1 `se` is still used for intervals and p-values. |
| 7a | AMBIGUOUS | Declared rule: if a vacancy draws re-entry but no former candidate is available, a newcomer fills it. The unconditional re-entry share is therefore below p_reentry. |
| 7b | AMBIGUOUS | Declared rule: E-S3 is the share of elections whose previous winner is on the ballot that this winner wins. A replicate with no such election is NaN and is dropped from all four contrasts for E-S3 only; `n_dropped` is reported. |

The mutation check now runs 33 mutants: the original 16 plus 17 that cover the auditor's survivors and the new columns. Result: 33 KILLED, 0 SURVIVED (`qc/MUTATION_RESULTS.csv`).

## Round 2

The round-2 report is `qc/audit_round2/SEMANTIC_CODE_AUDIT_R1_ROUND2.md`, written at commit fdc7de2. Verdict: **PASS**. All seven round-1 findings are resolved, and regime-A code is unchanged.

The auditor raised two MINOR test gaps on the new outputs. Both are closed by tests only:
- **R2-1**: the `n_M` count in `m_region_summary` was not tested.
- **R2-2**: the `choice_payoff_dependent` column in `named_choice_rows` was not tested.

The mutation check now runs 35 mutants and kills all 35.
