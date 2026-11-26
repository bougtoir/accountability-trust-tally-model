"""Regime A: exogenous-S election comparison (contract 03, E1-E9).

Units are persons. A person owns a position y and, under persistence, a latent mean mu.
Every random draw is keyed by (cell, chunk, stream, election) and indexed by person ID,
so all four arms see identical ballots, valences and potential achievement scores.
"""
import numpy as np

ARMS = {"BASE": (0, 0), "TRUST_ONLY": (1, 0), "TAU_ONLY": (0, 1), "BOTH": (1, 1)}
ESTIMANDS = ("mean_S_winner", "reversal_rate", "share_weight_lt1", "mean_weight", "incumbent_reelection", "turnout")
STREAM_PERSON, STREAM_TURNOVER, STREAM_VALENCE, STREAM_ACHIEVEMENT = 0, 1, 2, 3
ENTRY_CONTINUING, ENTRY_NEW, ENTRY_REENTRANT = 0, 1, 2


def trust_tau(assessed, s_prev, a_tau):
    """E2 and E6: TRUST = S and tau = S only for an eligible person; otherwise the normative default 1."""
    assessed = np.asarray(assessed, dtype=bool)
    s_prev = np.broadcast_to(np.asarray(s_prev, dtype=float), assessed.shape)
    trust = np.where(assessed, s_prev, 1.0)
    tau = np.where(assessed & bool(a_tau), s_prev, 1.0)
    return trust, tau


def choice_probs(U0, trust, a_trust, beta_trust, u_abs):
    """E3-E4: logit over candidates and abstention; returns (P[..., g, c], P_abs[..., g])."""
    U = np.asarray(U0, dtype=float) + (a_trust * beta_trust) * (np.asarray(trust, dtype=float) - 1.0)[..., None, :]
    m = np.maximum(U.max(axis=-1), u_abs)
    e = np.exp(U - m[..., None])
    ea = np.exp(u_abs - m)
    Z = e.sum(axis=-1) + ea
    return e / Z[..., None], ea / Z


def _argmax_lowest_id(score, pid):
    best = score.max(axis=-1, keepdims=True)
    return np.where(score == best, pid, np.iinfo(np.int64).max).min(axis=-1)


def election(U0, n_g, N, trust, tau, pid, a_trust, beta_trust, u_abs):
    """E3-E7 for one election (leading batch dimensions allowed)."""
    P, P_abs = choice_probs(U0, trust, a_trust, beta_trust, u_abs)
    V = N * np.einsum("...gc,g->...c", P, np.asarray(n_g, dtype=float))
    W = np.asarray(tau, dtype=float) * V
    pid = np.asarray(pid, dtype=np.int64)
    return {"P": P, "P_abs": P_abs, "V": V, "W": W, "turnout": V.sum(axis=-1),
            "winner_pid": _argmax_lowest_id(W, pid), "raw_winner_pid": _argmax_lowest_id(V, pid)}


def _rng(seed, cell_index, chunk_index, stream, k=0):
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(cell_index, chunk_index, stream, k)))


def build_trajectories(p, R, seed, cell_index, chunk_index):
    """Arm-independent ballots (pid), positions, valences and potential scores S* for R replicates."""
    P, K = int(p["P"]), int(p["K"])
    a, b = p["F"]
    n_person = P * K
    rp = _rng(seed, cell_index, chunk_index, STREAM_PERSON)
    y_person = rp.uniform(-1.0, 1.0, size=(R, n_person))
    mu_person = rp.beta(a, b, size=(R, n_person))

    pid = np.empty((R, K, P), dtype=np.int64)
    entry = np.zeros((R, K, P), dtype=np.int8)
    pid[:, 0, :] = np.arange(P)
    entry[:, 0, :] = ENTRY_NEW
    next_id = np.full(R, P, dtype=np.int64)
    appeared = np.zeros((R, n_person), dtype=bool)
    appeared[:, :P] = True
    rows = np.arange(R)
    for k in range(1, K):
        rt = _rng(seed, cell_index, chunk_index, STREAM_TURNOVER, k)
        stay = rt.uniform(size=(R, P)) < p["p_return"]
        want_reentry = rt.uniform(size=(R, P)) < p["p_reentry"]
        pick_key = rt.uniform(size=(R, P, n_person))
        prev = pid[:, k - 1, :]
        on_prev = np.zeros((R, n_person), dtype=bool)
        on_prev[rows[:, None], prev] = True
        taken = np.zeros((R, n_person), dtype=bool)
        cur = np.where(stay, prev, -1)
        for c in range(P):
            taken[rows[stay[:, c]], prev[stay[:, c], c]] = True
        for c in range(P):
            vac = ~stay[:, c]
            pool = appeared & ~on_prev & ~taken
            has_pool = pool.any(axis=1)
            re = vac & want_reentry[:, c] & has_pool
            choice = np.where(pool, pick_key[:, c, :], -1.0).argmax(axis=1)
            new = vac & ~re
            chosen = np.where(re, choice, np.where(new, next_id, cur[:, c]))
            cur[:, c] = chosen
            entry[:, k, c] = np.where(re, ENTRY_REENTRANT, np.where(new, ENTRY_NEW, ENTRY_CONTINUING))
            taken[rows, chosen] |= vac
            appeared[rows, chosen] |= vac
            next_id += new
        pid[:, k, :] = cur

    valence = np.empty((R, K, P))
    S_star = np.empty((R, K, P))
    for k in range(K):
        rv = _rng(seed, cell_index, chunk_index, STREAM_VALENCE, k)
        nu = rv.normal(0.0, p["sigma_nu"], size=(R, n_person))
        ra = _rng(seed, cell_index, chunk_index, STREAM_ACHIEVEMENT, k)
        persist = ra.uniform(size=(R, n_person)) < p["rho"]
        fresh = ra.beta(a, b, size=(R, n_person))
        s_k = np.where(persist, mu_person, fresh)
        valence[:, k, :] = np.take_along_axis(nu, pid[:, k, :], axis=1)
        S_star[:, k, :] = np.take_along_axis(s_k, pid[:, k, :], axis=1)
    y = np.take_along_axis(y_person, pid.reshape(R, -1), axis=1).reshape(R, K, P)
    return {"pid": pid, "entry": entry, "y": y, "valence": valence, "S_star": S_star,
            "y_person": y_person, "mu_person": mu_person}


def run_arm(traj, p, arm):
    """Sequential elections k = 0..K-1 for one arm; only the previous winner can be assessed."""
    a_trust, a_tau = ARMS[arm]
    pid, y, valence, S_star = traj["pid"], traj["y"], traj["valence"], traj["S_star"]
    R, K, P = pid.shape
    x_g = np.asarray(p["x_g"], dtype=float)
    shape = (R, K, P)
    out = {"assessed": np.zeros(shape, bool), "trust": np.ones(shape), "tau": np.ones(shape),
           "V": np.empty(shape), "W": np.empty(shape), "turnout": np.empty((R, K)),
           "winner_pid": np.empty((R, K), np.int64), "raw_winner_pid": np.empty((R, K), np.int64),
           "S_w": np.empty((R, K))}
    rows = np.arange(R)
    for k in range(K):
        if k > 0:
            assessed = pid[:, k, :] == out["winner_pid"][:, k - 1, None]
            trust, tau = trust_tau(assessed, out["S_w"][:, k - 1, None], a_tau)
            out["assessed"][:, k], out["trust"][:, k], out["tau"][:, k] = assessed, trust, tau
        U0 = -p["alpha"] * (x_g[None, :, None] - y[:, k, None, :]) ** 2 + valence[:, k, None, :]
        e = election(U0, p["n_g"], p["N"], out["trust"][:, k], out["tau"][:, k], pid[:, k],
                     a_trust, p["beta_trust"], p["u_abs"])
        out["V"][:, k], out["W"][:, k], out["turnout"][:, k] = e["V"], e["W"], e["turnout"]
        out["winner_pid"][:, k], out["raw_winner_pid"][:, k] = e["winner_pid"], e["raw_winner_pid"]
        wpos = np.argmax(pid[:, k, :] == e["winner_pid"][:, None], axis=1)
        out["S_w"][:, k] = S_star[rows, k, wpos]
    out["N"] = p["N"]
    return out


def estimands(out):
    """Per-replicate averages over elections k = 2..K (1-based); all lie in [0, 1]."""
    sl = slice(1, None)
    V, tau, T = out["V"][:, sl], out["tau"][:, sl], out["turnout"][:, sl]
    on_ballot = out["assessed"][:, sl].any(axis=-1)
    reelected = (out["winner_pid"][:, sl] == out["winner_pid"][:, :-1]) & on_ballot
    n_on = on_ballot.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        reel = np.where(n_on > 0, reelected.sum(axis=1) / n_on, np.nan)
    return {
        "mean_S_winner": out["S_w"][:, sl].mean(axis=1),
        "reversal_rate": (out["winner_pid"][:, sl] != out["raw_winner_pid"][:, sl]).mean(axis=1),
        "share_weight_lt1": (((tau < 1.0) * V).sum(-1) / T).mean(axis=1),
        "mean_weight": ((tau * V).sum(-1) / T).mean(axis=1),
        "incumbent_reelection": reel,
        "turnout": (T / out["N"]).mean(axis=1),
    }


def simulate_chunk(p, R, seed, cell_index, chunk_index):
    traj = build_trajectories(p, R, seed, cell_index, chunk_index)
    return {arm: estimands(run_arm(traj, p, arm)) for arm in ARMS}
