"""Auditor's extra semantic mutants (not in qc/mutation_check.py). Runs the audited test suite on a temp copy per mutant.
Usage: python3 audit_extra_mutants.py <tatsuki_r1 project dir>"""
import shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(sys.argv[1]).resolve()
M = [
 ("E-P1_window_includes_election1", "model.py", 'out["S_w"][:, sl].mean(axis=1)', 'out["S_w"].mean(axis=1)'),
 ("E-S1_reversal_always_zero", "model.py", '(out["winner_pid"][:, sl] != out["raw_winner_pid"][:, sl])', '(out["winner_pid"][:, sl] != out["winner_pid"][:, sl])'),
 ("E-S2_share_counts_weight_eq_1", "model.py", "(((tau < 1.0) * V)", "(((tau <= 1.0) * V)"),
 ("E-S2_mean_weight_unweighted", "model.py", '"mean_weight": ((tau * V).sum(-1) / T).mean(axis=1)', '"mean_weight": tau.mean(-1).mean(axis=1)'),
 ("E-S3_denominator_all_elections", "model.py", "reelected.sum(axis=1) / n_on", "reelected.sum(axis=1) / reelected.shape[1]"),
 ("E-S4_turnout_share_of_voters_not_N", "model.py", '"turnout": (T / out["N"]).mean(axis=1)', '"turnout": (T / T.max()).mean(axis=1)'),
 ("SE_divides_by_n", "analysis.py", "se = float(d.std(ddof=1) / np.sqrt(n))", "se = float(d.std(ddof=1) / n)"),
 ("CI_uses_z_0.95", "analysis.py", "Z975 = norm.ppf(0.975)", "Z975 = norm.ppf(0.95)"),
 ("p_one_sided", "analysis.py", "pval = float(2 * norm.sf(abs(mean) / se))", "pval = float(norm.sf(abs(mean) / se))"),
 ("interaction_sign_flipped", "analysis.py", "d = (y[a1] - y[a2]) - (y[b1] - y[b2])", "d = (y[a1] - y[a2]) + (y[b1] - y[b2])"),
 ("reentry_ignores_p_reentry", "model.py", "re = vac & want_reentry[:, c] & has_pool", "re = vac & has_pool"),
 ("valence_keyed_by_slot_not_person", "model.py", "valence[:, k, :] = np.take_along_axis(nu, pid[:, k, :], axis=1)", "valence[:, k, :] = nu[:, :P]"),
 ("S_star_keyed_by_slot_not_person", "model.py", "S_star[:, k, :] = np.take_along_axis(s_k, pid[:, k, :], axis=1)", "S_star[:, k, :] = s_k[:, :P]"),
 ("incumbent_exit_prob_differs", "model.py", 'stay = rt.uniform(size=(R, P)) < p["p_return"]', 'stay = rt.uniform(size=(R, P)) < p["p_return"] ** 2'),
 ("grid_choice_uses_smooth_for_indicator_rows", "theory.py", "dA = t[payoff][arm]", 'dA = t["smooth"][arm]'),
 ("grid_flag_constant_false", "theory.py", '"arm_sign_payoff_dependent": t["arm_sign_differs"][arm]', '"arm_sign_payoff_dependent": False'),
 # round 2: code added by the fixes
 ("R2_choice_flag_constant_false", "theory.py", '"choice_payoff_dependent": choose(B, dp, t["smooth"][arm]) != choose(B, dp, t["indicator"][arm]),', '"choice_payoff_dependent": False,'),
 ("R2_choice_flag_compares_same_payoff", "theory.py", '"choice_payoff_dependent": choose(B, dp, t["smooth"][arm]) != choose(B, dp, t["indicator"][arm]),', '"choice_payoff_dependent": choose(B, dp, t["smooth"][arm]) != choose(B, dp, t["smooth"][arm]),'),
 ("R2_region_counts_O", "theory.py", 'a["n_M"] += r["choice"] == "M"', 'a["n_M"] += r["choice"] == "O"'),
 ("R2_region_dep_count_zero", "theory.py", 'a["n_choice_payoff_dependent"] += bool(r["choice_payoff_dependent"])', 'a["n_choice_payoff_dependent"] += 0'),
 ("R2_named_choice_B_shift", "theory.py", 'NAMED_CHOICE_POINTS = (("C1", 0.15, 1.0), ("C1", 0.20, 1.0), ("C2", 0.15, 1.0))', 'NAMED_CHOICE_POINTS = (("C1", 0.15, 1.0), ("C1", 0.25, 1.0), ("C2", 0.15, 1.0))'),
 ("R2_named_choice_flag_false", "theory.py", '"choice": ch[pf], "choice_payoff_dependent": ch["smooth"] != ch["indicator"]})', '"choice": ch[pf], "choice_payoff_dependent": False})'),
 ("R2_se_pop_ddof1", "analysis.py", 'se_pop = float(d.std(ddof=0) / np.sqrt(n))', 'se_pop = float(d.std(ddof=1) / np.sqrt(n))'),
 ("R2_se_pop_over_n", "analysis.py", 'se_pop = float(d.std(ddof=0) / np.sqrt(n))', 'se_pop = float(d.std(ddof=0) / n)'),
 ("R2_ci_uses_se_pop", "analysis.py", '"ci_lo": mean - Z975 * se, "ci_hi": mean + Z975 * se', '"ci_lo": mean - Z975 * se_pop, "ci_hi": mean + Z975 * se_pop'),
 ("named_cases_C3_d0_changed", "theory.py", 'return {n: {"d0": c["d0"],', 'return {n: {"d0": c["d0"] + (0.2 if n == "C3" else 0.0),'),
]
rows = []
for name, f, old, new in M:
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / "pkg"; shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns("results*", ".pytest_cache", "__pycache__"))
        p = dst / "tatsuki_r1" / f; s = p.read_text(); assert s.count(old) == 1, (name, s.count(old))
        p.write_text(s.replace(old, new))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "tests"], cwd=dst, capture_output=True, text=True)
        first = next((l for l in r.stdout.splitlines() if l.startswith("FAILED")), "")
        rows.append((name, "KILLED" if r.returncode else "SURVIVED", first)); print(*rows[-1], flush=True)
print("survived:", sum(r[1] == "SURVIVED" for r in rows), "of", len(rows))
