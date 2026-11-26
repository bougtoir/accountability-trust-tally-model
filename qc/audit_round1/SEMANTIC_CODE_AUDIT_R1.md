# SEMANTIC_CODE_AUDIT_R1 — TATSUKI-R 1.0 independent semantic code audit

## 1. Audited object

| item | value |
|---|---|
| repository / branch | `bougtoir/wip` / `devin/1795687760-tatsuki-r1-impl` |
| commit audited | `17487d7afcb0a85522c72eed057bd7e4f8acd2d4` (includes `fb8de38` INTERACTION paired form and `17487d7` grid flag columns); first pass at `229a7b1e9` |
| contract (authoritative) | `tasuki-electoral-model/tatsuki_r10_incentive_contract_20261126/` 02–10, 12; context `tatsuki_r10_trust_dual_20261126/` 03, 04 |
| implementation | `tasuki-electoral-model/tatsuki_r1/` |
| `configs/RUN_CONFIG_R1_FROZEN.json` SHA-256 | `764be8f870c505c096b065e38da4d0fa2cf92befb1d28c6d173590071e93f01e` = content of `RUN_CONFIG_R1_FROZEN.sha256`; `configs/` byte-identical between `229a7b1e9` and `17487d7` |
| audit worktree | detached, read-only; nothing committed or pushed; config, manuscripts and PRs untouched |

Runs performed (all logs attached):

| run | result |
|---|---|
| `pytest -v tests` | 29 passed (`log_pytest_17487d7.txt`) |
| `scripts/reproduce_hand_examples.py` | 118 values, 0 mismatches; output byte-identical to checked-in `qc/HAND_EXAMPLES_REPRODUCED.csv` |
| `qc/mutation_check.py` | 16/16 implementer mutants killed (`log_mutation_check_17487d7.txt`) |
| `scripts/run_regime_B.py` | 9000 grid rows (13 columns incl. the 3 new flag columns), 10 named-case rows |
| `scripts/run_regime_A.py --cells 0,7,40,71 --R 2000` + `analyze_regime_A.py` | technical only (`kind=technical_check`); 96 contrast rows; β=0 cells 0 and 40: TRUST_ONLY−BASE and INTERACTION exactly 0 (`identical=True`, SE 0) for all 6 estimands. No main run, no all-cell `--R`. |
| auditor scalar reference + state-machine checks (`audit_independent_checks.py`) | 46 PASS, 0 FAIL (`log_independent_checks_17487d7.txt`) |
| auditor extra mutants (`audit_extra_mutants.py`) | 17 additional semantic mutants: 2 killed, **15 survive** (`log_extra_mutants_17487d7.txt`) |
| auditor regime-B choice-dependence check (`audit_regimeB_choice_dependence.py`) | 447 of 4500 (pledges,d0,β,arm,B,δp) keys change the M/O choice between payoffs; **76 carry no flag** |

## 2. Clause-by-clause table

Code paths are relative to `tatsuki_r1/`. `model.py` line ranges: `trust_tau` 15–21, `choice_probs` 24–31, `_argmax_lowest_id` 34–36, `election` 39–46, `_rng` 49–50, `build_trajectories` 53–110, `run_arm` 113–138, `estimands` 141–157. `theory.py`: `x_A` 17–21, payoffs 24–33, `expected_payoff` 36–41, `choose` 48–50, `case_table` 63–73, `grid_rows` 76–96. `analysis.py`: `CONTRASTS` 5–10, `holm` 14–23, `contrasts` 26–54.

### 2.1 Concept contract 02

| clause | code location | verdict | evidence |
|---|---|---|---|
| 02.1 identity: persons only; no party/slot/coalition/gov-opp | `model.py` whole; F02 | MATCH | State keys are pid, entry, y, valence, S_star, mu_person, assessed, trust, tau, V, W, winners only. Ballot positions are inert array columns; all draws indexed by person ID (`take_along_axis(…, pid)`). Grep of all package/script sources: no party/coalition/government/opposition field. |
| 02.2 scheduled single-winner elections; no register/C/C̄/REG/DUAL | `run_arm` loop; F21 | MATCH | One `election()` per k; no cumulative trust state; no `cumsum`/integral/register in sources. |
| 02.3 one aggregate S∈[0,1] per completed winner term; observed = S exactly | `build_trajectories` 100–107, `run_arm` 136–137 | MATCH | `S_w[k] = S_star[winner,k]`; S* is Beta draw or person μ, so in [0,1]; used unaltered at k+1. |
| 02.4 TRUST=S iff eligible else 1; `assessed` stored separately | `trust_tau` 15–21; `run_arm` 127–129 | MATCH | `trust = where(assessed, s_prev, 1)`; `out["assessed"]` separate bool array. Independent reference agrees exactly; mutant `unassessed_trust_zero` killed. |
| 02.5 U = U⁰ + a_trust·β·(TRUST−1); logit incl. abstention | `choice_probs` 24–31 | MATCH | Exact form; `u_abs` added as a fixed alternative, not shifted. Mutants `unnormalised_utility`, `abstention_dropped` killed. |
| 02.6 τ=S if eligible else 1; W=τV; τ never in U; applied once | `trust_tau`, `election` 39–46 | MATCH | `tau = where(assessed & a_tau, s_prev, 1)`; `W = tau*V` once; `choice_probs` has no τ argument. Mutants `tau_in_utility`, `tau_applied_twice`, `tau_ignores_eligibility` killed. |
| 02.7 one-shot: used only at next election; expires on win or loss; skip retires | `run_arm` 127 (`assessed = pid[:,k]==winner_pid[:,k-1]`) | MATCH | Only the k−1 winner can be assessed at k, with S of that term only; no carried state. Loser at k, skipper and re-entrant are unassessed (auditor trace T03–T07 PASS). |
| 02.8 four arms; identical persons, exits, RNG | `ARMS`; `simulate_chunk` 160–162 | MATCH | One `build_trajectories` call shared by all four `run_arm` calls; arms only change (a_trust,a_tau). |
| 02.9 regimes A and B never mixed | `model.py` (A) vs `theory.py` (B); scripts | MATCH | `model.py` imports nothing from `theory`; `theory` uses only `ARMS`; A and B scripts write separate outputs; no pooling code. |
| 02.10 claim limits | sources; F20 | MATCH | No honesty/effort/welfare/strategy-proof/IC wording in executable code (F20 regex; auditor re-grep). |
| 02.11 smooth W_j/(W_j+W_r) primary proxy ≠ electoral consequence; indicator tie ½; **any payoff-dependent conclusion reported as such** | `theory.py` 24–33, 63–96; `run_regime_B.py` | **MISMATCH** | Payoffs themselves MATCH (`expit(x)`; `1[x>0]+½·1[x=0]`, independent code). But the M/O choice ("region where M is chosen", an 08 output) differs between payoffs in 447 grid keys, and 76 of these have `payoff_dependent_BOTH_vs_single=False` **and** `arm_sign_payoff_dependent=False`. See Finding 1. |
| 02.12 no synergy claim; C2, C3, P6 reported with conditions | `case_table`; `REGIME_B_NAMED_CASES.csv` | MATCH | Named-case table reports Δ per arm, sign(BOTH−best single) per payoff, and both flags; no "BOTH dominates" generalisation in code. |
| 02.13 one ballot per voter; unequal weights reported | `election`; estimands `share_weight_lt1`, `mean_weight` | MATCH | V = N Σ n_g P_g; turnout ≤ N; S2 estimands computed from τ and V. |

### 2.2 Equations 03 (E1–E9)

| clause | code location | verdict | evidence |
|---|---|---|---|
| E1 e=1 iff won k−1 and in 𝒞_k | `run_arm` 127 | MATCH | Equality of current ballot pid with previous winner pid. |
| E2 TRUST | `trust_tau` | MATCH | see 02.4; scalar reference identical on 3000×30 replicates. |
| E3 utility | `choice_probs` | MATCH | see 02.5; §4 normalisation example reproduced (turnout 0.748, not 0.955). |
| E4 softmax with abstention, ΣP+P(∅)=1 | `choice_probs` | MATCH | Max-shifted log-sum-exp including `u_abs`; auditor check ΣP+P(∅)=1 to 1e-12. |
| E5 V = N Σ n_g P_g; T ≤ N | `election` | MATCH | §3 hand values 333.3→215.3, turnout 0.667/0.608 reproduced. |
| E6 τ | `trust_tau` | MATCH | see 02.6. |
| E7 W=τV; argmax W, tie → lowest person ID | `election`, `_argmax_lowest_id` | MATCH | Lowest ID among maxima, by person ID not ballot column; mutant `tie_highest_id` killed; F01 relabel test. |
| E8 (A) S* iid from F or person μ w.p. ρ; (B) F_P | `build_trajectories` 100–107; `theory.expected_payoff` | MATCH | `s = where(U<ρ, μ_person, fresh)`; marginal = F for all 9 (F,ρ) (means within 0.003), same-person lag-1 corr ≈ ρ² (0.25/0.81 observed). B uses supplied distributions only. |
| E9 after election k all pending assessments retired; new = S_winner,k | `run_arm` | MATCH | Stateless: assessment at k+1 is a function of winner_pid[k] and S_w[k] only. |

### 2.3 Propositions 05 (P1–P9)

| clause | code location | verdict | evidence |
|---|---|---|---|
| P1 x_A(1)=d₀; x_A(s)≤d₀ | `theory.x_A`; A: `trust_tau` | MATCH | Auditor check over full grid; A: S=1 record gives identical V and W to BASE (T09 trace). |
| P2 π_A nondecreasing in s | `theory.py` | MATCH | Auditor monotonicity check over s∈[0,1], both payoffs. |
| P3 M iff B ≤ δp_nextΔ; (a)–(d) | `choose` | MATCH | `-B + dp*Δ >= 0` → M (tie to M per 04 and frozen `tie_rule_choice`); F15, F16 test (b),(d); BASE Δ=0 everywhere. |
| P4 s_M=1 ⇒ Δ_BOTH ≥ max single | grid | MATCH | Auditor check on `det_1.0_0.4`, all d₀, β>0 (smooth and indicator). |
| P5 C1/C2/C3 values and choice consequences | `case_table`; `reproduce_hand_examples.py` | MATCH | Δ values to 4 d.p.; C1 B=0.15/0.20 and C2 B=0.15 choices reproduced in `qc/HAND_EXAMPLES_REPRODUCED.csv` (not in regime-B outputs, Finding 2). |
| P6 E[π(S)] not π(E[S]); lottery table | `expected_payoff` | MATCH | Probability-weighted sum of π over support; P6 values −0.0069/+0.0833/−0.0173 reproduced; mutant `payoff_of_mean` killed. |
| P7 regime separation; iid null | `model.py` vs `theory.py`; F13 | MATCH | No cross-imports; technical run cell 0 (ρ=0) TAU/BOTH contrasts on mean_S_winner within MC error. |
| P8 non-claims | sources | MATCH | No code asserting truthfulness, equilibrium or welfare. |
| P9 payoff dependence table and flagging | `case_table`, `REGIME_B_NAMED_CASES.csv` | MISMATCH | Named cases: all 5 rows of P9 reproduced and flagged as 05 states (C2 BOTH-vs-single not flagged, TRUST_ONLY per-arm flagged). Grid: choice-level dependence unflagged (Finding 1). |

### 2.4 State transitions 06 (T01–T13)

| clause | code location | verdict | evidence |
|---|---|---|---|
| T01 newcomer: new ID, own y, unassessed | `build_trajectories` 70–93, 108 | MATCH | `next_id` increments; `y = y_person[pid]`; assessed=0, TRUST=τ=1. |
| T02 winner runs and wins | `run_arm` | MATCH | trace: assessed, TRUST=τ=S_k; new assessment S_{k+1}. |
| T03 winner runs and loses: consumed | `run_arm` | MATCH | F23 trace (τ=0.05 loses) and auditor trace. |
| T04 winner skips: retired | `build_trajectories`, `run_arm` | MATCH | Absent at k+1 ⇒ no assessment can be used later. |
| T05 skipper re-enters at k+2+: same ID and y, unassessed | turnover 83–93 | MATCH | Pool = appeared ∧ ¬on ballot k−1 ∧ ¬taken; auditor: 2000 re-entrants absent at k−1, present earlier; same y. |
| T06 never-won loser runs: unassessed | `run_arm` | MATCH | auditor trace. |
| T07 winner of k−1 who lost at k: unassessed at k+1 | `run_arm` | MATCH | F23 asserts; auditor trace. |
| T08 continuous winner: S of immediately preceding term only | `run_arm` | MATCH | auditor trace with S sequence 0.9, 0.05, 0.8. |
| T09 S=1 ≡ T01 behaviour | `trust_tau` | MATCH | V, W identical to BASE. |
| T10 permanent exit, no inheritance | turnover | MATCH | Replacement is new ID or re-entrant; no field copied from vacated column (F11, auditor). |
| T11 BASE stores, ignores | `run_arm` | MATCH | trust stored; W=V; winner = raw winner. |
| T12 TRUST_ONLY τ=1 | `trust_tau` | MATCH | τ≡1; trust stored. |
| T13 TAU_ONLY trust ignored in utility | `choice_probs` (a_trust=0) | MATCH | U = U⁰. |

### 2.5 Experiment plan 08 and frozen config

| clause | code location | verdict | evidence |
|---|---|---|---|
| arms in same replicate with CRN | `simulate_chunk`, `_rng` | MATCH | Streams keyed by (seed, cell, chunk, stream, k) and indexed by person; auditor: same (person,k) gets identical S*, valence, y across different turnover settings (2219 cells). |
| no future-information leakage | `run_arm` | MATCH | Auditor: overwriting S* for terms ≥k leaves elections 0..k unchanged; mutant `future_S_leak` killed. |
| F, ρ, β_trust, p_return grid; 72 cells | config `regime_A.grid`; `config.cells` | MATCH | Exact values; 3×3×4×2=72 in frozen order. |
| fixed design P,K,N,x_g,n_g,y~U(−1,1),α,σ_ν,u_abs,p_reentry | config `regime_A.fixed`; `build_trajectories` | MATCH | Values identical to 08 table. |
| turnover: each candidate stays w.p. p_return; vacancies re-entrant w.p. p_reentry else new (context 03 M1 / 04 l.10) | turnover 70–93 | MATCH (empty-pool case AMBIGUOUS) | P(stay)=0.700; P(re-entry \| vacancy, pool non-empty)=0.302; with empty pool a newcomer fills the seat, so unconditional share 0.283. Contract silent on empty pool (Finding 7). |
| R = 40 000; chunk 10 000; seed 20261126 | config; `run_regime_A.py` | MATCH | R read from config; `--R` marks `kind=technical_check`. |
| window k=2..K (1-based) | `estimands` `slice(1,None)` | MATCH | auditor loop recomputation identical. |
| E-P1/E-N0 mean winner S | `estimands`; `analyze_regime_A.py` 42 role | MATCH | role `structural_null_check` iff ρ=0 for mean_S_winner. |
| E-S1 reversal argmax W ≠ argmax V | `estimands` | MATCH | both with lowest-ID tie. |
| E-S2 share of cast ballots with weight<1; mean weight | `estimands` | MATCH | Σ1[τ<1]V/T and ΣτV/T. |
| E-S3 incumbent re-election rate | `estimands` | AMBIGUOUS | Denominator = elections where previous winner runs; replicate NaN if never, then dropped from all 4 contrasts (Finding 7). |
| E-S4 turnout | `estimands` | MATCH | T/N. |
| estimands in [0,1] | `estimands` | MATCH | auditor: 0 out-of-range values. |
| I = BOTH − TRUST − TAU + BASE | `analysis.CONTRASTS`, `contrasts` | MATCH | Paired form `(BOTH−TAU)−(TRUST−BASE)` is algebraically identical; exact 0 for pairwise-identical arms (technical run β=0). |
| SE per-replicate contrast; bounds 0.005 / 0.01 | `contrasts`; config `precision_bound` | MATCH (bound check AMBIGUOUS) | SE = sd(ddof=1)/√n. Worst-case contrast (±1 half/half, n=40 000) gives SE 0.00500006 > 0.005 (Finding 6). |
| 95% CI, two-sided normal test | `contrasts` | MATCH | z_{0.975}; p = 2·sf(\|m\|/se); SE=0 handled as p=1 if mean 0. |
| Holm over 4 contrasts per (estimand, cell) | `holm`, `contrasts` | MATCH | Step-down with monotone running max, cap 1; independent recomputation identical; mutant `bonferroni_not_holm` killed. |
| regime B: no MC, R n/a | `theory.py` | MATCH | Deterministic expectation over discrete supports. |
| regime B grid B, δp, d₀, β, pledges, P6 lottery | config `regime_B`; `grid_rows` | MATCH | 5 pledge sets × 3 d₀ × 5 β × 2 payoffs × 4 arms × 15 (B,δp) = 9000 rows. |
| named cases C1, C2, C3 (d₀=0.3), P6 d₀=0, 0.3 | config `named_cases`; `case_table` | MATCH | values as 05. |
| outputs: region where M chosen per arm and payoff | `grid_rows` `choice` | MATCH | per-row choice present for both payoffs. |
| outputs: sign Δ_BOTH − max single | `grid_rows`, named cases | MATCH | `_sign` with tolerance 1e-12. |
| outputs: payoff-dependence flag | `grid_rows`, named cases | MISMATCH | flag covers only sign(BOTH−best single) and per-arm sign of Δ; payoff-dependent M/O choices left unflagged (Finding 1). |
| frozen config transcribes 08 exactly | `RUN_CONFIG_R1_FROZEN.json` | MATCH (one narrowing) | Every numeric value matches. `payoff_dependence_flag` is defined more narrowly than 02.11/04/09 F27 ("any conclusion"); this is the source of Finding 1. Config was not changed by the auditor. |
| regime B never pooled with A | scripts | MATCH | separate outputs, no joint table. |

### 2.6 Tests F01–F27 (does the test check what 09 says?)

| clause | code location | verdict | evidence |
|---|---|---|---|
| F01 relabel / tie lowest ID | `test_F01_*` | MATCH | permutation test + direct tie. |
| F02 no party/slot fields | `test_F02_*` | MATCH | grep + state keys. |
| F03 TRUST=S iff assessed; flag stored | `test_F03_*` | MATCH | kills 3 mutants. |
| F04 τ eligibility, skip, one-shot | `test_F04_*` | MATCH | T02–T07 rows. |
| F05 β=0 equality; exact null contrasts | `test_F05_*` (2 tests) | MATCH | exact array equality; new test checks `identical` and p=1. Does not pin sign of I (mutant `interaction_sign_flipped` survives; Finding 3). |
| F06 a_tau=0 ⇒ W=V | `test_F06_*` | MATCH | |
| F07 S=1 equals BASE | `test_F07_*` | MATCH | |
| F08, F09, F10 hand values | `test_F08–F10` | MATCH | 333.3→215.3, W 133.3, turnout 0.667/0.608/0.748. |
| F11 entrant/re-entrant metadata, person-owned y | `test_F11_*` | MATCH (weak) | Metadata and y checked; p_reentry frequency not checked (mutant `reentry_ignores_p_reentry` survives; Finding 5). |
| F12 CRN keyed by person and election; no future S | `test_F12_*` | UNTESTED for valence | S* keying and future leakage tested; valence keyed by ballot column instead of person survives (Finding 5). |
| F13 ρ=0 null; ρ>0 run without party data | `test_F13_iid_structural_null` | UNTESTED (second half vacuous) | ρ>0 part asserts only `set(Y9)==set(ARMS)` (Finding 4). |
| F14 scenario lint | `test_F14_*` | MATCH | |
| F15, F16, F17, F18, F19 | `test_F15–F19` | MATCH | hand values 05; mutants `choice_tie_to_O`, `payoff_of_mean`, `indicator_tie_zero` killed. |
| F20, F21, F22/F24 lint | `test_F20–F22_F24` | MATCH | regex lint over sources; F24 hash of v2–v4 outputs not checked (lint only). |
| F23 full state machine | `test_F23_*` | MATCH | T01, T02, T03, T07 traced; T05/T10 via F11. |
| F25 indicator independent of smooth | `test_F25_*` | MATCH | |
| F26 R from config; reported SE ≤ bound | `test_F26_*` | UNTESTED for SE formula | Uses synthetic Bernoulli data and checks only an upper bound; SE÷n, z=1.645, one-sided p all survive (Finding 3). |
| F27 flag set for every payoff-dependent regime-B conclusion | `test_F27_*` (2 tests) | MISMATCH | Named cases checked; grid test checks presence of keys and one C1 row; `arm_sign_payoff_dependent=False` constant and indicator rows using smooth Δ both survive; choice-level dependence never tested (Findings 1, 3). |
| estimand definitions E-P1…E-S4 (08, no dedicated F-test) | — | UNTESTED | 6 estimand mutants survive (Finding 4). |

## 3. Findings

1. **MAJOR — payoff-dependent pledge choices are not flagged (02.11, 04, 05 P9, 08 outputs, 09 F27).**
   The flag in `theory.grid_rows`/`case_table` is only `sign(Δ_BOTH − max single)` differing between payoffs, plus per-arm `sign(Δ_A)`. The 08 output "region where M is chosen, per arm and payoff" is itself a regime-B conclusion; it changes between payoffs in 447 of 4500 grid keys, and 76 of them carry `payoff_dependent_BOTH_vs_single=False` and `arm_sign_payoff_dependent=False`.
   Failing state: `pledges=det_1.0_0.4, d0=0, beta=0, arm=TAU_ONLY, B=0.2, delta_p_next=0.5`. Smooth: Δ=0.2143, D=−0.0929 → **O**. Indicator: Δ=0.5, D=+0.05 → **M**. Both flags False. Other unflagged groups: `P6_lottery/TAU_ONLY` (20 keys), `det_0.5_0.1/TAU_ONLY` (15), `det_0.5_0.1/TRUST_ONLY` (7), `P6_lottery/TRUST_ONLY` (7), BOTH rows (17).
   Any reader filtering on the flag columns would treat these M-regions as payoff-robust, which hides exactly the dependence the author asked not to hide. The frozen config's `payoff_dependence_flag` text is narrower than 02.11 ("any conclusion"), so code matches config but not the contract.
   Fix (no config value changes): add a per-key column such as `choice_payoff_dependent = choice_smooth != choice_indicator` (and a region-level summary per arm), and test it in F27.

2. **MINOR — named-case choice claims are not in the regime-B outputs.** 05 P5 states C1 (B=0.15, 0.20 at δp=1) and C2 (B=0.15) choices. B=0.15 is not on the grid, and `REGIME_B_NAMED_CASES.csv` has no choice columns. The claims are reproduced only in `qc/HAND_EXAMPLES_REPRODUCED.csv` and tests. Failing state: a reader of `REGIME_B_NAMED_CASES.csv` cannot see "C2: TRUST→M, TAU→M, BOTH→O at B=0.15".

3. **MINOR — inference and flag code is not pinned by tests (F05, F26, F27).** Surviving mutants (all tests still pass): `SE = sd/n` instead of `sd/√n`; `Z975 = norm.ppf(0.95)`; one-sided p; INTERACTION `(BOTH−TAU)+(TRUST−BASE)`; grid indicator rows using smooth Δ for `choice`; `arm_sign_payoff_dependent` constant False. The current code is correct (auditor recomputation), but regressions in these places would go undetected. Failing input for F26: `contrasts()` with SE divided by n returns se≈2.5e-5 ≤ 0.005 and passes.

4. **MINOR — estimand definitions are untested; F13 second half is vacuous.** Surviving mutants: window including election 1; reversal rate always 0; share counting τ≤1; unweighted mean τ; re-election denominator = all elections; turnout ÷ max T instead of N. F13's ρ>0 part checks only `set(Y9) == set(ARMS)`. Code is correct (auditor loop recomputation over k=2..K, 0 mismatches).

5. **MINOR — turnover and CRN tests are partial (F11, F12).** Surviving mutants: re-entry ignoring `p_reentry` (every vacancy with a pool is a re-entrant); valence keyed by ballot column instead of person; stay probability `p_return²`. Code is correct (auditor: P(stay)=0.700, P(re-entry | pool non-empty)=0.302, person-keyed valence identical across turnover settings).

6. **MINOR — SE bound check can fail at the bound itself.** 08 bounds the population SD by 1 (Popoviciu), but `se_within_bound` compares the ddof=1 sample SE. Failing input: arm−BASE contrast of 20 000 values +1 and 20 000 values −1 gives SE 0.0050000625 > 0.005, so `se_within_bound=False` although the plan's bound holds. Practically irrelevant for [0,1] estimands with realistic SD, but the report should say which SD the bound applies to.

7. **MINOR — two unspecified edge rules (AMBIGUOUS, not mismatches).**
   (a) Empty re-entry pool: a vacancy that draws re-entry but has no eligible former candidate gets a newcomer, so the unconditional re-entry share is 0.283, not 0.30. Contract does not say. State: k=1 vacancies (pool is always empty at k=1 when p_return=0.7 and all previous candidates are on ballot k−1).
   (b) E-S3 denominator: rate over elections where the previous winner runs; a replicate where that never happens is NaN and dropped from all four contrasts for that estimand (`n_dropped` reported). State: p_return=0.7, short K, a replicate in which no incumbent ever runs again.
   Both rules should be declared in the results documentation.

No MISMATCH was found in E1–E9, T01–T13, CRN, persistence, turnover, estimand computation, SE/CI/Holm, the E[π(S)] rule, tie rules, or the absence of party/slot/government-opposition/register concepts. Regime A and regime B are kept separate.

## 4. Overall verdict

**FAIL** — one MAJOR finding (Finding 1: payoff-dependent M/O choices in the regime-B grid are not flagged, contrary to 02.11 / F27). Findings 2–7 are MINOR. Fixing Finding 1 needs one added output column and a test; no frozen-config value, regime-A code or result changes.

## 5. Attached evidence

- `audit_independent_checks.py`, `audit_extra_mutants.py`, `audit_regimeB_choice_dependence.py` (auditor scripts)
- `log_pytest_17487d7.txt`, `log_hand_examples_17487d7.txt`, `log_mutation_check_17487d7.txt`, `log_regime_B_17487d7.txt`, `log_independent_checks_17487d7.txt`, `log_extra_mutants_17487d7.txt`, `log_regimeB_choice_dependence_17487d7.txt`, `log_techA_run_17487d7.txt`
- `REGIME_B_GRID.csv` (SHA-256 `9ab71919…33dc8b`), `REGIME_B_NAMED_CASES.csv` (`0840b173…8ef8da`) regenerated at 17487d7
- `REGIME_A_CONTRASTS_technical_R2000.csv`, `REGIME_A_ARM_MEANS_technical_R2000.csv` (technical check only, not results)
