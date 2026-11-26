"""Semantic mutants of tatsuki_r1; each must be detected (killed) by tests F01-F27."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUTANTS = [
    ("tau_ignores_eligibility", "model.py", "tau = np.where(assessed & bool(a_tau), s_prev, 1.0)", "tau = np.where(bool(a_tau), np.nan_to_num(s_prev, nan=1.0), 1.0)"),
    ("unassessed_trust_zero", "model.py", "trust = np.where(assessed, s_prev, 1.0)", "trust = np.where(assessed, s_prev, 0.0)"),
    ("unnormalised_utility", "model.py", "(np.asarray(trust, dtype=float) - 1.0)", "(np.asarray(trust, dtype=float))"),
    ("tau_in_utility", "model.py", "e = election(U0, p[\"n_g\"], p[\"N\"], out[\"trust\"][:, k], out[\"tau\"][:, k]", "e = election(U0 + np.log(out[\"tau\"][:, k])[:, None, :], p[\"n_g\"], p[\"N\"], out[\"trust\"][:, k], out[\"tau\"][:, k]"),
    ("tau_applied_twice", "model.py", "W = np.asarray(tau, dtype=float) * V", "W = np.asarray(tau, dtype=float) ** 2 * V"),
    ("assessment_not_one_shot", "model.py", "assessed = pid[:, k, :] == out[\"winner_pid\"][:, k - 1, None]", "assessed = (pid[:, k, :] == out[\"winner_pid\"][:, k - 1, None]) | ((pid[:, k, :] == out[\"winner_pid\"][:, max(k - 2, 0), None]) & (k > 1))"),
    ("tie_highest_id", "model.py", "return np.where(score == best, pid, np.iinfo(np.int64).max).min(axis=-1)", "return np.where(score == best, pid, -1).max(axis=-1)"),
    ("future_S_leak", "model.py", "out[\"S_w\"][:, k] = S_star[rows, k, wpos]", "out[\"S_w\"][:, k] = S_star[rows, min(k + 1, K - 1), wpos]"),
    ("rho_ignored", "model.py", "s_k = np.where(persist, mu_person, fresh)", "s_k = fresh"),
    ("reentry_pool_includes_leavers", "model.py", "pool = appeared & ~on_prev & ~taken", "pool = appeared & ~taken"),
    ("abstention_dropped", "model.py", "Z = e.sum(axis=-1) + ea", "Z = e.sum(axis=-1) + 0 * ea"),
    ("indicator_tie_zero", "theory.py", "np.where(x == 0, 0.5, 0.0)", "np.where(x == 0, 0.0, 0.0)"),
    ("payoff_of_mean", "theory.py", "return float(np.sum(w * PAYOFFS[payoff](x_A(s, d0, beta, a_trust, a_tau))))", "return float(PAYOFFS[payoff](x_A(np.sum(w * s), d0, beta, a_trust, a_tau)))"),
    ("choice_tie_to_O", "theory.py", "return \"M\" if -B + dp * delta_A >= 0 else \"O\"", "return \"M\" if -B + dp * delta_A > 0 else \"O\""),
    ("flag_on_any_arm_sign", "theory.py", "res[\"payoff_dependent\"] = sb[\"smooth\"] != sb[\"indicator\"]", "res[\"payoff_dependent\"] = any(arm_signs[\"smooth\"][a] != arm_signs[\"indicator\"][a] for a in ARMS)"),
    ("bonferroni_not_holm", "analysis.py", "running = max(running, min(1.0, (m - rank) * p[i]))", "running = min(1.0, m * p[i])"),
    ("estimand_window_includes_election1", "model.py", 'out["S_w"][:, sl].mean(axis=1)', 'out["S_w"].mean(axis=1)'),
    ("reversal_always_zero", "model.py", '(out["winner_pid"][:, sl] != out["raw_winner_pid"][:, sl])', '(out["winner_pid"][:, sl] != out["winner_pid"][:, sl])'),
    ("share_counts_weight_eq_1", "model.py", "(((tau < 1.0) * V)", "(((tau <= 1.0) * V)"),
    ("mean_weight_unweighted", "model.py", '"mean_weight": ((tau * V).sum(-1) / T).mean(axis=1)', '"mean_weight": tau.mean(-1).mean(axis=1)'),
    ("reelection_denominator_all", "model.py", "reelected.sum(axis=1) / n_on", "reelected.sum(axis=1) / reelected.shape[1]"),
    ("turnout_over_max", "model.py", '"turnout": (T / out["N"]).mean(axis=1)', '"turnout": (T / T.max()).mean(axis=1)'),
    ("se_divides_by_n", "analysis.py", "se = float(d.std(ddof=1) / np.sqrt(n))", "se = float(d.std(ddof=1) / n)"),
    ("ci_z_095", "analysis.py", "Z975 = norm.ppf(0.975)", "Z975 = norm.ppf(0.95)"),
    ("p_one_sided", "analysis.py", "pval = float(2 * norm.sf(abs(mean) / se))", "pval = float(norm.sf(abs(mean) / se))"),
    ("interaction_sign_flipped", "analysis.py", "d = (y[a1] - y[a2]) - (y[b1] - y[b2])", "d = (y[a1] - y[a2]) + (y[b1] - y[b2])"),
    ("reentry_ignores_p_reentry", "model.py", "re = vac & want_reentry[:, c] & has_pool", "re = vac & has_pool"),
    ("valence_keyed_by_ballot_column", "model.py", "valence[:, k, :] = np.take_along_axis(nu, pid[:, k, :], axis=1)", "valence[:, k, :] = nu[:, :P]"),
    ("stay_prob_squared", "model.py", 'stay = rt.uniform(size=(R, P)) < p["p_return"]', 'stay = rt.uniform(size=(R, P)) < p["p_return"] ** 2'),
    ("grid_indicator_choice_from_smooth", "theory.py", "dA = t[payoff][arm]", 'dA = t["smooth"][arm]'),
    ("grid_arm_flag_constant_false", "theory.py", '"arm_sign_payoff_dependent": t["arm_sign_differs"][arm]', '"arm_sign_payoff_dependent": False'),
    ("grid_choice_flag_constant_false", "theory.py", '"choice_payoff_dependent": choose(B, dp, t["smooth"][arm]) != choose(B, dp, t["indicator"][arm])', '"choice_payoff_dependent": False'),
    ("region_counts_O", "theory.py", 'a["n_M"] += r["choice"] == "M"', 'a["n_M"] += r["choice"] == "O"'),
    ("named_choice_flag_constant_false", "theory.py", '"choice": ch[pf], "choice_payoff_dependent": ch["smooth"] != ch["indicator"]', '"choice": ch[pf], "choice_payoff_dependent": False'),
    ("se_bound_uses_sample_sd", "analysis.py", "se_pop = float(d.std(ddof=0) / np.sqrt(n))", "se_pop = float(d.std(ddof=1) / np.sqrt(n))"),
]


def main():
    rows = []
    for name, fname, old, new in MUTANTS:
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "pkg"
            shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns("results*", ".pytest_cache", "__pycache__"))
            f = dst / "tatsuki_r1" / fname
            src = f.read_text()
            assert src.count(old) == 1, (name, src.count(old))
            f.write_text(src.replace(old, new))
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "tests"], cwd=dst, capture_output=True, text=True)
            killed = r.returncode != 0
            first = next((l for l in r.stdout.splitlines() if l.startswith("FAILED")), "")
            rows.append((name, "KILLED" if killed else "SURVIVED", first))
            print(name, rows[-1][1], first)
    out = ROOT / "qc" / "MUTATION_RESULTS.csv"
    with out.open("w") as fh:
        fh.write("mutant,status,first_failing_test\n")
        for r in rows:
            fh.write(f'{r[0]},{r[1]},"{r[2]}"\n')
    return 0 if all(r[1] == "KILLED" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
