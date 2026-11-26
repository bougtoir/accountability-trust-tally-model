"""Falsification tests F01-F27 (contract 09). Written before the implementation."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from tatsuki_r1 import analysis, config, model, theory

PKG = Path(__file__).resolve().parents[1] / "tatsuki_r1"
SRC = {f.name: f.read_text() for f in PKG.glob("*.py")}
ARMS = ("BASE", "TRUST_ONLY", "TAU_ONLY", "BOTH")


def small_params(**kw):
    p = dict(P=3, K=12, N=10_000, alpha=1.0, sigma_nu=0.3, u_abs=-1.0, p_reentry=0.3,
             x_g=[-1.0, -0.5, 0.0, 0.5, 1.0], n_g=[0.2] * 5,
             F=[2.0, 4.0], rho=0.5, beta_trust=1.0, p_return=0.7)
    p.update(kw)
    return p


def two_cand(s, beta=1.0, a_trust=1, a_tau=1, u_abs=0.0, U0=((0.0, 0.0),), n_g=(1.0,), assessed=(True, False)):
    assessed = np.array(assessed)
    s_prev = np.array([s, np.nan])
    trust, tau = model.trust_tau(assessed, s_prev, a_tau)
    return model.election(np.array(U0), np.array(n_g), 1000, trust, tau, np.array([0, 1]), a_trust, beta, u_abs)


# F01
def test_F01_relabel_invariance():
    rng = np.random.default_rng(1)
    U0 = rng.normal(size=(5, 3))
    trust = np.array([0.4, 1.0, 1.0])
    tau = np.array([0.4, 1.0, 1.0])
    pid = np.array([7, 2, 9])
    a = model.election(U0, np.full(5, 0.2), 1000, trust, tau, pid, 1, 1.0, -1.0)
    perm = np.array([2, 0, 1])
    b = model.election(U0[:, perm], np.full(5, 0.2), 1000, trust[perm], tau[perm], pid[perm], 1, 1.0, -1.0)
    assert a["winner_pid"] == b["winner_pid"]
    assert a["raw_winner_pid"] == b["raw_winner_pid"]
    np.testing.assert_allclose(a["V"][perm], b["V"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(a["W"][perm], b["W"], rtol=0, atol=1e-12)


def test_F01_tie_goes_to_lowest_person_id():
    U0 = np.zeros((1, 2))
    out = model.election(U0, np.array([1.0]), 1000, np.ones(2), np.ones(2), np.array([5, 3]), 0, 0.0, 0.0)
    assert out["winner_pid"] == 3 and out["raw_winner_pid"] == 3


# F02
def test_F02_no_party_or_slot_fields():
    pat = re.compile(r"party|parties|coalition|govern|opposition|slot|ruling", re.I)
    hits = [(n, m.group()) for n, s in SRC.items() for m in pat.finditer(s)]
    assert hits == []
    cfg = config.load_frozen()
    assert not pat.search(json.dumps(cfg))


# F03
def test_F03_unassessed_default_is_normative_and_flagged():
    trust, tau = model.trust_tau(np.array([True, False]), np.array([0.3, np.nan]), 1)
    np.testing.assert_array_equal(trust, [0.3, 1.0])
    np.testing.assert_array_equal(tau, [0.3, 1.0])
    traj = model.build_trajectories(small_params(), 200, 11, 0, 0)
    out = model.run_arm(traj, small_params(), "BOTH")
    unassessed = ~out["assessed"]
    assert np.all(out["trust"][unassessed] == 1.0)
    assert np.all(out["tau"][unassessed] == 1.0)
    # an assessed record keeps its measured S, even when the record happens to be 1
    k = np.arange(1, out["assessed"].shape[1])
    assert out["assessed"][:, 0].sum() == 0
    assert out["assessed"][:, k].sum(axis=2).max() <= 1


# F04
def test_F04_eligibility_and_one_shot_expiry():
    p = small_params(p_return=0.7)
    traj = model.build_trajectories(p, 300, 12, 0, 0)
    out = model.run_arm(traj, p, "BOTH")
    R, K, P = traj["pid"].shape
    for r in range(R):
        for k in range(1, K):
            prev = out["winner_pid"][r, k - 1]
            for c in range(P):
                elig = traj["pid"][r, k, c] == prev
                assert out["assessed"][r, k, c] == elig
                if elig:
                    assert out["tau"][r, k, c] == out["S_w"][r, k - 1]
                    assert out["trust"][r, k, c] == out["S_w"][r, k - 1]
                else:
                    assert out["tau"][r, k, c] == 1.0 and out["trust"][r, k, c] == 1.0
    tr = model.build_trajectories(p, 300, 12, 0, 0)
    o2 = model.run_arm(tr, p, "TRUST_ONLY")
    assert np.all(o2["tau"] == 1.0)


# F05
def test_F05_beta_zero_ablation():
    p = small_params(beta_trust=0.0)
    traj = model.build_trajectories(p, 300, 13, 0, 0)
    o = {a: model.run_arm(traj, p, a) for a in ARMS}
    for a, b in (("TRUST_ONLY", "BASE"), ("BOTH", "TAU_ONLY")):
        for key in ("winner_pid", "raw_winner_pid", "V", "W", "turnout", "S_w"):
            np.testing.assert_array_equal(o[a][key], o[b][key])


def test_F05_beta_zero_contrasts_exactly_null():
    p = small_params(beta_trust=0.0)
    Y = model.simulate_chunk(p, 500, 21, 0, 0)
    for e in model.ESTIMANDS:
        res = analysis.contrasts({a: Y[a][e] for a in ARMS})
        assert res["TRUST_ONLY-BASE"]["identical"] and res["TRUST_ONLY-BASE"]["p"] == 1.0
        assert res["INTERACTION"]["identical"] and res["INTERACTION"]["p"] == 1.0
    rng = np.random.default_rng(3)
    a, b = rng.uniform(size=1000) * 0.1, rng.uniform(size=1000) * 7.3
    res = analysis.contrasts({"BASE": b, "TRUST_ONLY": b.copy(), "TAU_ONLY": a, "BOTH": a.copy()})
    assert res["INTERACTION"]["identical"] and res["INTERACTION"]["se"] == 0.0


# F06
def test_F06_tau_off_ablation():
    p = small_params()
    traj = model.build_trajectories(p, 300, 14, 0, 0)
    o = {a: model.run_arm(traj, p, a) for a in ARMS}
    np.testing.assert_array_equal(o["BASE"]["W"], o["BASE"]["V"])
    np.testing.assert_array_equal(o["TRUST_ONLY"]["W"], o["TRUST_ONLY"]["V"])
    assert np.all(o["BASE"]["winner_pid"] == o["BASE"]["raw_winner_pid"])


# F07
def test_F07_perfect_record_equals_base():
    base = two_cand(1.0, a_trust=0, a_tau=0)
    for at, au in ((1, 0), (0, 1), (1, 1)):
        o = two_cand(1.0, a_trust=at, a_tau=au)
        np.testing.assert_array_equal(o["V"], base["V"])
        np.testing.assert_array_equal(o["W"], base["W"])
    p = small_params(F=[1e9, 1.0], rho=0.0)  # S* = 1 up to floating point
    traj = model.build_trajectories(p, 100, 15, 0, 0)
    traj["S_star"][:] = 1.0
    o = {a: model.run_arm(traj, p, a) for a in ARMS}
    for a in ARMS[1:]:
        np.testing.assert_array_equal(o[a]["winner_pid"], o["BASE"]["winner_pid"])
        np.testing.assert_array_equal(o[a]["W"], o["BASE"]["W"])
    for s in (0.0, 0.3, 0.99):
        P = model.choice_probs(np.zeros((1, 2)), np.array([s, 1.0]), 1, 2.0, 0.0)[0]
        assert P[0, 0] < P[0, 1]


# F08 / F09 / F10 (hand example 03 section 3)
def test_F08_trust_changes_choice_not_tau():
    o = two_cand(0.4, a_trust=1, a_tau=0)
    np.testing.assert_allclose(o["V"], [215.3, 392.3], atol=0.05)
    np.testing.assert_array_equal(o["W"], o["V"])
    assert o["winner_pid"] == 1


def test_F09_tau_changes_tally_not_utility():
    o = two_cand(0.4, a_trust=0, a_tau=1)
    np.testing.assert_allclose(o["V"], [333.33, 333.33], atol=0.01)
    np.testing.assert_allclose(o["W"], [133.33, 333.33], atol=0.01)
    b = two_cand(0.4, a_trust=1, a_tau=1)
    np.testing.assert_allclose(b["W"], [86.1, 392.3], atol=0.05)
    assert b["winner_pid"] == 1
    # in the full model, raw ballots under TAU_ONLY equal BASE in every election (tau never enters U)
    p = small_params()
    traj = model.build_trajectories(p, 200, 20, 0, 0)
    vb = model.run_arm(traj, p, "BASE")
    vt = model.run_arm(traj, p, "TAU_ONLY")
    np.testing.assert_array_equal(vt["V"], vb["V"])
    np.testing.assert_array_equal(vt["raw_winner_pid"], vb["raw_winner_pid"])


def test_F10_ballot_accounting_and_normalisation():
    base = two_cand(0.4, a_trust=0, a_tau=0)
    assert base["turnout"] == pytest.approx(666.67, abs=0.01)
    tr = two_cand(0.4, a_trust=1, a_tau=0)
    assert tr["turnout"] == pytest.approx(608.0, abs=0.5)
    assert np.allclose(tr["P"].sum(-1) + tr["P_abs"], 1.0)
    o = two_cand(0.5, beta=2.0, a_trust=1, a_tau=0, U0=((1.0, 0.0), (0.0, 1.5)), n_g=(0.5, 0.5))
    np.testing.assert_allclose(o["V"], [198.1, 549.7], atol=0.1)
    assert o["turnout"] / 1000 == pytest.approx(0.748, abs=5e-4)


# F11
def test_F11_person_owned_position_and_reentry():
    p = small_params(p_return=0.5, p_reentry=0.9, K=20)
    traj = model.build_trajectories(p, 300, 16, 0, 0)
    R, K, P = traj["pid"].shape
    seen_reentry = 0
    srt = np.sort(traj["pid"], axis=-1)
    assert np.all(srt[..., 1:] != srt[..., :-1])  # a person holds at most one ballot line
    for r in range(R):
        for k in range(K):
            for c in range(P):
                q = traj["pid"][r, k, c]
                assert traj["y"][r, k, c] == traj["y_person"][r, q]
                if traj["entry"][r, k, c] == 2:
                    seen_reentry += 1
                    assert q not in traj["pid"][r, k - 1]
                    assert np.any(traj["pid"][r, :k - 1] == q)
                if traj["entry"][r, k, c] == 1:
                    assert not np.any(traj["pid"][r, :k] == q)
    assert seen_reentry > 0
    out = model.run_arm(traj, p, "BOTH")
    assert not np.any(out["assessed"][traj["entry"] > 0])


# F12
def test_F12_common_random_numbers_and_no_future_leakage():
    p = small_params()
    t1 = model.build_trajectories(p, 200, 17, 3, 1)
    t2 = model.build_trajectories(p, 200, 17, 3, 1)
    for key in ("pid", "y", "valence", "S_star", "entry"):
        np.testing.assert_array_equal(t1[key], t2[key])
    o = {a: model.run_arm(t1, p, a) for a in ARMS}
    for a in ARMS:
        r_, k_ = np.indices(o[a]["winner_pid"].shape)
        wpos = np.argmax(t1["pid"] == o[a]["winner_pid"][..., None], axis=-1)
        np.testing.assert_array_equal(o[a]["S_w"], t1["S_star"][r_, k_, wpos])
    # persistence: rho = 1 gives S* = mu of the person in every term; rho = 0 never reads mu
    t1p = model.build_trajectories(small_params(rho=1.0), 50, 17, 3, 1)
    np.testing.assert_array_equal(t1p["S_star"], np.take_along_axis(
        t1p["mu_person"], t1p["pid"].reshape(50, -1), axis=1).reshape(t1p["pid"].shape))
    t0p = model.build_trajectories(small_params(rho=0.0), 50, 17, 3, 1)
    assert not np.any(t0p["S_star"] == np.take_along_axis(
        t0p["mu_person"], t0p["pid"].reshape(50, -1), axis=1).reshape(t0p["pid"].shape))
    # changing S* of the last term must not change any earlier election
    t3 = {k: v.copy() for k, v in t1.items()}
    t3["S_star"][:, -1, :] = 0.0
    o3 = model.run_arm(t3, p, "BOTH")
    np.testing.assert_array_equal(o3["winner_pid"], o["BOTH"]["winner_pid"])


# F13
def test_F13_iid_structural_null():
    p = small_params(rho=0.0, beta_trust=2.0, K=10)
    Y = model.simulate_chunk(p, 4000, 18, 0, 0)
    base = Y["BASE"]["mean_S_winner"]
    for a in ARMS[1:]:
        d = Y[a]["mean_S_winner"] - base
        se = d.std(ddof=1) / np.sqrt(d.size)
        assert abs(d.mean()) < 4 * se + 1e-12
    p9 = small_params(rho=0.9, beta_trust=2.0, K=10)
    Y9 = model.simulate_chunk(p9, 500, 18, 0, 0)
    assert set(Y9) == set(ARMS)
    pat = re.compile(r"party|parties|coalition|govern|opposition|slot|ruling", re.I)
    traj = model.build_trajectories(p9, 50, 18, 0, 0)
    assert not any(pat.search(k) for k in list(traj) + list(model.run_arm(traj, p9, "BOTH")) + list(Y9["BOTH"]))
    assert all(np.isfinite(Y9[a]["mean_S_winner"]).all() for a in ARMS)


# F14
def test_F14_theoretical_scenarios_only():
    cfg = config.load_frozen()
    Fs = [tuple(f) for f in cfg["regime_A"]["grid"]["F"]]
    assert Fs == [(1.0, 1.0), (2.0, 4.0), (4.0, 2.0)]
    assert [a / (a + b) for a, b in Fs] == pytest.approx([0.5, 1 / 3, 2 / 3])
    blob = json.dumps(cfg) + "".join(SRC.values())
    for forbidden in ("0.7989", "0.3732", "0.6017", "0.5552", "0.5912", "polimeter", "thomson", "trudeau"):
        assert forbidden not in blob.lower()


# F15 / F16 / F17 / F18 / F19
def test_F15_large_B_gives_O():
    for case in theory.named_cases().values():
        for payoff in ("smooth", "indicator"):
            for arm in ARMS:
                d = theory.delta(case["dist_M"], case["dist_O"], arm, case["d0"], case["beta"], payoff)
                assert theory.choose(0.51, 0.5, d) == "O"


def test_F16_p_next_zero():
    for arm in ARMS:
        d = theory.delta([(1.0, 1.0)], [(0.0, 1.0)], arm, 0.0, 2.0, "smooth")
        assert theory.choose(0.01, 0.0, d) == "O"
        assert theory.choose(0.0, 0.0, d) == "M"


def test_F17_equal_distributions_vs_equal_means():
    for arm in ARMS:
        assert theory.delta([(0.3, 1.0)], [(0.3, 1.0)], arm, 0.2, 1.0, "smooth") == 0.0
    c = theory.case_table(theory.named_cases()["P6_d0_0"])
    np.testing.assert_allclose([c["smooth"][a] for a in ARMS], [0.0, -0.0069, 0.0833, -0.0173], atol=5e-5)
    np.testing.assert_allclose([c["indicator"][a] for a in ARMS], [0.0, -0.25, -0.25, -0.25], atol=1e-12)
    c3 = theory.case_table(theory.named_cases()["P6_d0_0.3"])
    np.testing.assert_allclose([c3["smooth"][a] for a in ARMS], [0.0, -0.0030, 0.1157, 0.0032], atol=5e-5)
    np.testing.assert_allclose([c3["indicator"][a] for a in ARMS], [0.0, -0.5, -0.5, -0.5], atol=1e-12)


def test_F18_C1_per_arm():
    c = theory.case_table(theory.named_cases()["C1"])
    np.testing.assert_allclose([c["smooth"][a] for a in ARMS], [0.0, 0.1207, 0.1880, 0.2688], atol=5e-5)
    choices = {a: theory.choose(0.20, 1.0, c["smooth"][a]) for a in ARMS}
    assert choices == {"BASE": "O", "TRUST_ONLY": "O", "TAU_ONLY": "O", "BOTH": "M"}


def test_F19_nonadditivity_C2_C3():
    c2 = theory.case_table(theory.named_cases()["C2"])
    np.testing.assert_allclose([c2["smooth"][a] for a in ARMS], [0.0, 0.1742, 0.3446, 0.1248], atol=5e-5)
    ch = {a: theory.choose(0.15, 1.0, c2["smooth"][a]) for a in ARMS[1:]}
    assert ch == {"TRUST_ONLY": "M", "TAU_ONLY": "M", "BOTH": "O"}
    c3 = theory.case_table(theory.named_cases()["C3"])
    np.testing.assert_allclose([c3["smooth"][a] for a in ARMS], [0.0, 0.0748, 0.1162, 0.1788], atol=5e-5)
    assert [c3["indicator"][a] for a in ARMS] == [0.0, 1.0, 1.0, 0.0]


# F20 / F21 / F22 / F24
def test_F20_claim_lint():
    pat = re.compile(r"honest|effort|welfare|strategy.?proof|incentive.?compatib|manipulation.?resist", re.I)
    assert [n for n, s in SRC.items() if pat.search(s)] == []


def test_F21_no_confidence_register():
    pat = re.compile(r"Cbar|C_bar|register|integrat|cumsum|trapz|confidence", re.I)
    assert [n for n, s in SRC.items() if pat.search(s)] == []


def test_F22_F24_no_legacy_imports_or_outputs():
    pat = re.compile(r"tatsuki_pop|minimal_pop|results_v|create_figures|exploitab|fig4_adversarial|fig6", re.I)
    assert [n for n, s in SRC.items() if pat.search(s)] == []


# F23
def test_F23_state_machine_trace():
    p = small_params(K=4, p_return=1.0, rho=0.0)
    traj = model.build_trajectories(p, 1, 19, 0, 0)
    # fixed ballot: persons 0,1,2 every election; person 0 always favoured
    traj["pid"][:] = np.array([0, 1, 2])
    traj["valence"][:] = np.array([3.0, 0.0, 0.0])
    traj["y"][:] = 0.0
    traj["S_star"][0, :, 0] = [0.9, 0.05, 0.8, 0.7]
    traj["entry"][:] = 0
    o = model.run_arm(traj, p, "BOTH")
    # k0: no record, 0 wins (T01); k1: 0 assessed with 0.9 wins (T02); k2: 0 assessed with 0.05
    assert o["winner_pid"][0, 0] == 0 and o["winner_pid"][0, 1] == 0
    assert o["tau"][0, 1, 0] == 0.9 and o["tau"][0, 2, 0] == 0.05
    w2 = o["winner_pid"][0, 2]
    assert w2 != 0  # tau = 0.05 removes 95% of the tally (T03)
    assert not o["assessed"][0, 3, 0]  # loser at k2 is unassessed at k3 (T07)
    assert o["assessed"][0, 3, w2]


# F25 / F26 / F27
def test_F25_indicator_independent_of_smooth():
    assert theory.payoff_indicator(0.0) == 0.5
    assert theory.payoff_indicator(1e-9) == 1.0 and theory.payoff_indicator(-1e-9) == 0.0
    assert theory.payoff_indicator(-np.inf) == 0.0 and theory.payoff_smooth(-np.inf) == 0.0
    c1 = theory.case_table(theory.named_cases()["C1"])
    assert [c1["indicator"][a] for a in ARMS] == [0.0, 0.0, 0.0, 0.0]
    c2 = theory.case_table(theory.named_cases()["C2"])
    assert [c2["indicator"][a] for a in ARMS] == [0.0, 0.0, 1.0, 0.0]
    assert "payoff_smooth" not in theory.payoff_indicator.__code__.co_names


def test_F26_R_from_frozen_config_and_SE_bound():
    cfg = config.load_frozen()
    assert cfg["regime_A"]["R"] == 40_000
    assert len(config.cells(cfg)) == 72
    rng = np.random.default_rng(0)
    R = cfg["regime_A"]["R"]
    Y = {a: rng.integers(0, 2, R).astype(float) for a in ARMS}
    res = analysis.contrasts(Y)
    for name in ("TRUST_ONLY-BASE", "TAU_ONLY-BASE", "BOTH-BASE"):
        assert res[name]["se"] <= 1 / np.sqrt(R)
    assert res["INTERACTION"]["se"] <= 2 / np.sqrt(R)
    assert analysis.holm([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.09, 0.09, 0.5])


def test_F27_payoff_dependence_flag():
    cases = theory.named_cases()
    flags = {n: theory.case_table(cases[n])["payoff_dependent"] for n in ("C1", "C2", "C3", "P6_d0_0", "P6_d0_0.3")}
    assert flags == {"C1": True, "C2": False, "C3": True, "P6_d0_0": True, "P6_d0_0.3": True}


def test_F27_grid_rows_carry_flags():
    rows = theory.grid_rows()
    keys = {"sign_BOTH_minus_best_single", "payoff_dependent_BOTH_vs_single", "arm_sign_payoff_dependent"}
    assert all(keys <= set(r) for r in rows)
    for r in rows:
        if r["pledges"] == "det_0.9_0.4" and r["d0"] == 0.0 and r["beta"] == 1.0:
            assert r["payoff_dependent_BOTH_vs_single"] is True  # = C1


def test_F27_choice_level_payoff_dependence():
    rows = theory.grid_rows()
    idx = {(r["pledges"], r["d0"], r["beta"], r["arm"], r["B"], r["delta_p_next"], r["payoff"]): r for r in rows}
    for r in rows:
        d = theory.delta(*_pledge_dists(r["pledges"]), r["arm"], r["d0"], r["beta"], r["payoff"])
        assert r["Delta"] == pytest.approx(d, abs=1e-12) and r["choice"] == theory.choose(r["B"], r["delta_p_next"], d)
        other = idx[(r["pledges"], r["d0"], r["beta"], r["arm"], r["B"], r["delta_p_next"],
                     "indicator" if r["payoff"] == "smooth" else "smooth")]
        assert r["choice_payoff_dependent"] == (r["choice"] != other["choice"])
        sm = theory.delta(*_pledge_dists(r["pledges"]), r["arm"], r["d0"], r["beta"], "smooth")
        ind = theory.delta(*_pledge_dists(r["pledges"]), r["arm"], r["d0"], r["beta"], "indicator")
        assert r["arm_sign_payoff_dependent"] == (np.sign(round(sm, 12)) != np.sign(round(ind, 12)))
    r = idx[("det_1.0_0.4", 0.0, 0.0, "TAU_ONLY", 0.2, 0.5, "smooth")]
    assert r["choice"] == "O" and r["choice_payoff_dependent"]
    assert idx[("det_1.0_0.4", 0.0, 0.0, "TAU_ONLY", 0.2, 0.5, "indicator")]["choice"] == "M"
    reg = theory.m_region_summary(rows)
    assert sum(x["n_choice_payoff_dependent"] for x in reg) == sum(r["choice_payoff_dependent"] for r in rows)
    for x in reg:
        sel = [r for r in rows if (r["pledges"], r["d0"], r["beta"], r["arm"], r["payoff"]) ==
               (x["pledges"], x["d0"], x["beta"], x["arm"], x["payoff"])]
        assert x["n_keys"] == len(sel) == 15
        assert x["n_M"] == sum(r["choice"] == "M" for r in sel)
        assert x["n_choice_payoff_dependent"] == sum(r["choice_payoff_dependent"] for r in sel)


def test_F18_named_choice_points_match_contract_05():
    rows = theory.named_choice_rows()
    ch = {(r["case"], r["B"], r["arm"], r["payoff"]): r["choice"] for r in rows}
    for r in rows:
        assert r["choice_payoff_dependent"] == (ch[(r["case"], r["B"], r["arm"], "smooth")] != ch[(r["case"], r["B"], r["arm"], "indicator")])
    assert any(r["choice_payoff_dependent"] for r in rows)
    got = {(r["case"], r["B"], r["arm"]): r["choice"] for r in rows if r["payoff"] == "smooth"}
    exp = {("C1", 0.15): ("O", "M", "M"), ("C1", 0.20): ("O", "O", "M"), ("C2", 0.15): ("M", "M", "O")}
    for (c, B), e in exp.items():
        assert tuple(got[(c, B, a)] for a in ARMS[1:]) == e


def _pledge_dists(name):
    cfg = config.load_frozen()["regime_B"]["pledges"]
    if name == "P6_lottery":
        return cfg["P6_lottery"]["M"], cfg["P6_lottery"]["O"]
    m, o = (float(v) for v in name.split("_")[1:])
    return [[m, 1.0]], [[o, 1.0]]


def test_F26_contrast_inference_pinned():
    from scipy.stats import norm
    rng = np.random.default_rng(11)
    n = 400
    base, trust, tau = rng.uniform(size=n), rng.uniform(size=n), rng.uniform(size=n)
    both = tau + 0.3 * rng.uniform(size=n)
    res = analysis.contrasts({"BASE": base, "TRUST_ONLY": trust, "TAU_ONLY": tau, "BOTH": both})
    for name, d in (("TRUST_ONLY-BASE", trust - base), ("TAU_ONLY-BASE", tau - base), ("BOTH-BASE", both - base),
                    ("INTERACTION", both - trust - tau + base)):
        r = res[name]
        se = d.std(ddof=1) / np.sqrt(n)
        assert r["mean"] == pytest.approx(d.mean()) and r["se"] == pytest.approx(se)
        assert r["se_pop"] == pytest.approx(d.std(ddof=0) / np.sqrt(n))
        assert r["ci_lo"] == pytest.approx(d.mean() - 1.959963985 * se)
        assert r["ci_hi"] == pytest.approx(d.mean() + 1.959963985 * se)
        assert r["p"] == pytest.approx(2 * norm.sf(abs(d.mean()) / se))
    one = np.ones(10)
    r = analysis.contrasts({"BASE": 0 * one, "TRUST_ONLY": one, "TAU_ONLY": 0 * one, "BOTH": 0 * one})
    assert r["INTERACTION"]["mean"] == -1.0
    pm = np.r_[np.ones(20_000), -np.ones(20_000)]
    r = analysis.contrasts({"BASE": 0 * pm, "TRUST_ONLY": pm, "TAU_ONLY": pm, "BOTH": pm})
    assert r["TRUST_ONLY-BASE"]["se_pop"] <= 0.005 < r["TRUST_ONLY-BASE"]["se"]


def _reference_estimands(out):
    R, K, P = out["V"].shape
    res = {e: np.empty(R) for e in model.ESTIMANDS}
    for r in range(R):
        S, rev, sh, mw, tu, on, re_ = [], [], [], [], [], 0, 0
        for k in range(1, K):
            V, tau = out["V"][r, k], out["tau"][r, k]
            T = V.sum()
            S.append(out["S_w"][r, k])
            rev.append(out["winner_pid"][r, k] != out["raw_winner_pid"][r, k])
            sh.append(sum(V[c] for c in range(P) if tau[c] < 1.0) / T)
            mw.append(sum(tau[c] * V[c] for c in range(P)) / T)
            tu.append(T / out["N"])
            if out["assessed"][r, k].any():
                on += 1
                re_ += out["winner_pid"][r, k] == out["winner_pid"][r, k - 1]
        res["mean_S_winner"][r], res["reversal_rate"][r] = np.mean(S), np.mean(rev)
        res["share_weight_lt1"][r], res["mean_weight"][r], res["turnout"][r] = np.mean(sh), np.mean(mw), np.mean(tu)
        res["incumbent_reelection"][r] = re_ / on if on else np.nan
    return res


def test_estimands_match_reference_loop():
    p = small_params(K=8, beta_trust=2.0, p_return=0.7)
    traj = model.build_trajectories(p, 300, 5, 0, 0)
    for arm in ("TAU_ONLY", "BOTH"):
        out = model.run_arm(traj, p, arm)
        got, ref = model.estimands(out), _reference_estimands(out)
        for e in model.ESTIMANDS:
            np.testing.assert_allclose(got[e], ref[e], rtol=0, atol=1e-12, equal_nan=True)
        assert ref["reversal_rate"].mean() > 0 and 0 < ref["share_weight_lt1"].mean() < 1
        assert np.nanmean(ref["incumbent_reelection"]) < 1 and ref["turnout"].std() > 0


def test_F11_turnover_probabilities():
    R, K = 20_000, 5
    for p_reentry in (0.0, 0.3):
        p = small_params(K=K, p_return=0.7, p_reentry=p_reentry)
        tr = model.build_trajectories(p, R, 9, 0, 0)
        pid, entry = tr["pid"], tr["entry"]
        assert (entry[:, 1:] == model.ENTRY_CONTINUING).mean() == pytest.approx(0.7, abs=0.01)
        vac, pool_nonempty = [], []
        for k in range(2, K):
            before = np.zeros((R, pid.shape[2] * K), bool)
            for j in range(k):
                before[np.arange(R)[:, None], pid[:, j]] = True
            before[np.arange(R)[:, None], pid[:, k - 1]] = False
            vac.append(entry[:, k, 0] != model.ENTRY_CONTINUING)
            pool_nonempty.append(before.any(axis=1))
        reent = np.concatenate([entry[:, k, 0] == model.ENTRY_REENTRANT for k in range(2, K)])
        m = np.concatenate(vac) & np.concatenate(pool_nonempty)
        assert reent[m].mean() == pytest.approx(p_reentry, abs=0.02)


def test_F12_valence_and_score_keyed_by_person():
    p = small_params(K=6, p_return=0.7)
    R = 200
    tr = model.build_trajectories(p, R, 4, 2, 1)
    n_person = p["P"] * p["K"]
    for k in range(p["K"]):
        nu = model._rng(4, 2, 1, model.STREAM_VALENCE, k).normal(0.0, p["sigma_nu"], size=(R, n_person))
        np.testing.assert_array_equal(tr["valence"][:, k], np.take_along_axis(nu, tr["pid"][:, k], axis=1))
    assert (tr["pid"] >= p["P"]).any()
