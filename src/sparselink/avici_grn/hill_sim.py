"""Fast vectorized nonlinear Hill-kinetics ODE/SDE GRN simulator.

Strictly synthetic (zero external data).
Convention: A[i, j] is directed edge j -> i (row i = target, col j = regulator),
diagonal is 0, sign(A[i, j]) > 0 is activation, < 0 is repression.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

HILL_TOPOLOGIES: tuple[str, ...] = ("hub_tf", "scalefree", "modular", "erdos_renyi")
TRAJ_TOPOLOGIES: tuple[str, ...] = (
    "cascade_branch",
    "toggle_multistable",
    "oscillator_cycle",
    "dense_motif",
    "hub_tf",
    "modular",
)
HillRegime = Literal["hill_mf", "hill_kokd", "hill_sc", "hill_sc_traj"]


@dataclass
class HillGraphParams:
    A: npt.NDArray[np.float32]  # (N, N) signed weighted adjacency, j -> i
    act_idx: npt.NDArray[np.int32]  # (N, D_act) padded regulator indices
    act_mask: npt.NDArray[np.float64]  # (N, D_act) 1.0 if real edge else 0.0
    act_h: npt.NDArray[np.float64]  # (N, D_act) Hill exponent
    act_k: npt.NDArray[np.float64]  # (N, D_act) threshold K
    act_w: npt.NDArray[np.float64]  # (N, D_act) normalized additive weights
    has_act: npt.NDArray[np.bool_]  # (N,)
    rep_idx: npt.NDArray[np.int32]  # (N, D_rep) padded regulator indices
    rep_mask: npt.NDArray[np.float64]  # (N, D_rep) 1.0 if real edge else 0.0
    rep_h: npt.NDArray[np.float64]  # (N, D_rep) Hill exponent
    rep_k: npt.NDArray[np.float64]  # (N, D_rep) threshold K
    rep_w: npt.NDArray[np.float64]  # (N, D_rep) normalized additive weights
    has_rep: npt.NDArray[np.bool_]  # (N,)
    act_blend: npt.NDArray[np.float64]  # (N, 1) 0=AND(prod), 0.5=mixed, 1=OR/additive
    rep_blend: npt.NDArray[np.float64]  # (N, 1) 0=multiplicative(prod), 1=additive
    basal: npt.NDArray[np.float64]  # (N, 1) basal transcription rate
    alpha: npt.NDArray[np.float64]  # (N, 1) max transcription rate
    decay: npt.NDArray[np.float64]  # (N, 1) degradation rate
    topology: str


def generate_hill_graph(
    n_nodes: int,
    rng: np.random.Generator,
    topology: str | None = None,
    max_in_degree: int = 6,
) -> tuple[npt.NDArray[np.float32], str]:
    """Generate a directed signed sparse GRN A (N, N) with A[i, j] = edge j -> i."""
    topo = topology if topology is not None else str(rng.choice(HILL_TOPOLOGIES))
    avg_in_deg = float(rng.uniform(1.5, 2.8 if n_nodes >= 20 else 2.3))
    target_edges = max(n_nodes, int(round(n_nodes * avg_in_deg)))
    max_possible = n_nodes * (n_nodes - 1)
    target_edges = min(target_edges, max_possible // 2)

    adj = np.zeros((n_nodes, n_nodes), dtype=bool)

    if topo == "hub_tf":
        n_tfs = max(2, min(n_nodes - 1, int(round(n_nodes * rng.uniform(0.18, 0.35)))))
        tfs = rng.choice(n_nodes, size=n_tfs, replace=False)
        # Power-law weights over TFs so a few master TFs have higher out-degree
        tf_weights = rng.pareto(1.5, size=n_tfs) + 0.5
        tf_weights /= tf_weights.sum()
        in_deg = np.zeros(n_nodes, dtype=np.int32)
        for _ in range(target_edges * 4):
            if int(adj.sum()) >= target_edges:
                break
            if rng.random() < 0.85:
                j = int(rng.choice(tfs, p=tf_weights))
            else:
                j = int(rng.integers(0, n_nodes))
            i = int(rng.integers(0, n_nodes))
            if i != j and not adj[i, j] and in_deg[i] < max_in_degree:
                adj[i, j] = True
                in_deg[i] += 1

    elif topo == "scalefree":
        # Preferential out-degree attachment (regulators have scale-free out-degree)
        out_deg = np.ones(n_nodes, dtype=np.float64) * 0.5
        in_deg = np.zeros(n_nodes, dtype=np.int32)
        for _ in range(target_edges * 4):
            if int(adj.sum()) >= target_edges:
                break
            probs = out_deg / out_deg.sum()
            j = int(rng.choice(n_nodes, p=probs))
            i = int(rng.integers(0, n_nodes))
            if i != j and not adj[i, j] and in_deg[i] < max_in_degree:
                adj[i, j] = True
                out_deg[j] += 1.5
                in_deg[i] += 1

    elif topo == "modular":
        n_mods = max(2, min(6, n_nodes // 12))
        mod_ids = np.arange(n_nodes) % n_mods
        rng.shuffle(mod_ids)
        mod_members = [np.where(mod_ids == m)[0] for m in range(n_mods)]
        in_deg = np.zeros(n_nodes, dtype=np.int32)
        for _ in range(target_edges * 4):
            if int(adj.sum()) >= target_edges:
                break
            m = int(rng.integers(0, n_mods))
            members = mod_members[m]
            if len(members) < 2:
                continue
            j = int(rng.choice(members))
            if rng.random() < 0.75:
                i = int(rng.choice(members))
            else:
                i = int(rng.integers(0, n_nodes))
            if i != j and not adj[i, j] and in_deg[i] < max_in_degree:
                adj[i, j] = True
                in_deg[i] += 1

    else:  # erdos_renyi
        p = min(0.4, avg_in_deg / max(n_nodes - 1, 1))
        rand_mat = rng.random((n_nodes, n_nodes))
        np.fill_diagonal(rand_mat, 1.0)
        adj = rand_mat < p
        # Cap in-degree
        for i in range(n_nodes):
            regs = np.where(adj[i])[0]
            if len(regs) > max_in_degree:
                drop = rng.choice(regs, size=len(regs) - max_in_degree, replace=False)
                adj[i, drop] = False

    # Guarantee at least 1 off-diagonal edge
    np.fill_diagonal(adj, False)
    if not np.any(adj):
        adj[1, 0] = True

    # Assign activation (+1) vs repression (-1) signs and continuous weights
    p_act = float(rng.uniform(0.50, 0.80))
    n_edges = int(adj.sum())
    signs = np.where(rng.random(n_edges) < p_act, 1.0, -1.0)
    mags = rng.uniform(0.5, 1.5, size=n_edges)
    A = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    A[adj] = (signs * mags).astype(np.float32)
    return A, topo


def build_hill_params(
    A: npt.NDArray[np.float32],
    topology: str,
    rng: np.random.Generator,
    steep_hill: bool = False,
) -> HillGraphParams:
    """Pack sparse directed signed graph A into padded dense regulator tensors for fast ODE/SDE."""
    N = A.shape[0]
    act_lists = [np.where(A[i] > 0.0)[0] for i in range(N)]
    rep_lists = [np.where(A[i] < 0.0)[0] for i in range(N)]

    d_act = max((len(lst) for lst in act_lists), default=0)
    d_rep = max((len(lst) for lst in rep_lists), default=0)
    d_act_pad = max(d_act, 1)
    d_rep_pad = max(d_rep, 1)

    act_idx = np.zeros((N, d_act_pad), dtype=np.int32)
    act_mask = np.zeros((N, d_act_pad), dtype=np.float64)
    act_h = np.ones((N, d_act_pad), dtype=np.float64) * 2.0
    act_k = np.ones((N, d_act_pad), dtype=np.float64) * 0.5
    act_w = np.zeros((N, d_act_pad), dtype=np.float64)
    has_act = np.zeros(N, dtype=bool)

    rep_idx = np.zeros((N, d_rep_pad), dtype=np.int32)
    rep_mask = np.zeros((N, d_rep_pad), dtype=np.float64)
    rep_h = np.ones((N, d_rep_pad), dtype=np.float64) * 2.0
    rep_k = np.ones((N, d_rep_pad), dtype=np.float64) * 0.5
    rep_w = np.zeros((N, d_rep_pad), dtype=np.float64)
    has_rep = np.zeros(N, dtype=bool)

    for i in range(N):
        al = act_lists[i]
        if len(al) > 0:
            has_act[i] = True
            k_len = len(al)
            act_idx[i, :k_len] = al
            act_mask[i, :k_len] = 1.0
            h_lo, h_hi = (2.0, 5.5) if steep_hill else (1.5, 4.0)
            act_h[i, :k_len] = rng.uniform(h_lo, h_hi, size=k_len)
            act_k[i, :k_len] = rng.uniform(0.25, 0.75, size=k_len)
            w = np.abs(A[i, al]).astype(np.float64)
            act_w[i, :k_len] = w / max(float(w.sum()), 1e-8)

        rl = rep_lists[i]
        if len(rl) > 0:
            has_rep[i] = True
            k_len = len(rl)
            rep_idx[i, :k_len] = rl
            rep_mask[i, :k_len] = 1.0
            h_lo, h_hi = (2.0, 5.5) if steep_hill else (1.5, 4.0)
            rep_h[i, :k_len] = rng.uniform(h_lo, h_hi, size=k_len)
            rep_k[i, :k_len] = rng.uniform(0.25, 0.75, size=k_len)
            w = np.abs(A[i, rl]).astype(np.float64)
            rep_w[i, :k_len] = w / max(float(w.sum()), 1e-8)

    # Mix of AND-like (0.0), mixed (0.5), and OR/additive-like (1.0) across networks/genes
    net_rule = float(rng.choice([0.0, 0.5, 1.0]))
    if rng.random() < 0.5:
        act_blend = np.full((N, 1), net_rule, dtype=np.float64)
    else:
        act_blend = rng.choice([0.0, 0.5, 1.0], size=(N, 1)).astype(np.float64)
    rep_blend = rng.choice([0.0, 0.0, 0.5, 1.0], size=(N, 1)).astype(np.float64)

    decay = rng.uniform(0.5, 1.5, size=(N, 1))
    alpha = decay * rng.uniform(0.8, 1.25, size=(N, 1))

    # Basal transcription: root TFs (no regulators) have basal=1.0; regulated genes have low leak
    basal = np.where(
        (~has_act & ~has_rep)[:, None],
        1.0,
        rng.uniform(0.02, 0.18, size=(N, 1)),
    )

    return HillGraphParams(
        A=A,
        act_idx=act_idx,
        act_mask=act_mask,
        act_h=act_h,
        act_k=act_k,
        act_w=act_w,
        has_act=has_act,
        rep_idx=rep_idx,
        rep_mask=rep_mask,
        rep_h=rep_h,
        rep_k=rep_k,
        rep_w=rep_w,
        has_rep=has_rep,
        act_blend=act_blend,
        rep_blend=rep_blend,
        basal=basal,
        alpha=alpha,
        decay=decay,
        topology=topology,
    )


def _hill_regulatory_rate(
    X: npt.NDArray[np.float64],
    p: HillGraphParams,
) -> npt.NDArray[np.float64]:
    """Compute g(X) in [0, 1] of shape (N, M) vectorized over all genes and samples."""
    N, M = X.shape
    X_pos = np.clip(X, 0.0, 20.0)

    # Activators: (N, D_act, M)
    if np.any(p.has_act):
        xr = X_pos[p.act_idx] / p.act_k[:, :, None]
        xr_h = np.power(np.clip(xr, 0.0, 20.0), p.act_h[:, :, None])
        h_act = xr_h / (1.0 + xr_h)  # (N, D_act, M)

        # Additive weighted average
        f_act_add = np.sum(h_act * p.act_w[:, :, None], axis=1)  # (N, M)
        # Multiplicative (AND-like): padded slots set to 1.0
        h_act_masked = np.where(p.act_mask[:, :, None] > 0.5, h_act, 1.0)
        f_act_mul = np.prod(h_act_masked, axis=1)  # (N, M)
        f_act = p.act_blend * f_act_add + (1.0 - p.act_blend) * f_act_mul
        f_act = np.where(p.has_act[:, None], f_act, 1.0)
    else:
        f_act = np.ones((N, M), dtype=np.float64)

    # Repressors: (N, D_rep, M)
    if np.any(p.has_rep):
        xr = X_pos[p.rep_idx] / p.rep_k[:, :, None]
        xr_h = np.power(np.clip(xr, 0.0, 20.0), p.rep_h[:, :, None])
        h_rep = 1.0 / (1.0 + xr_h)  # (N, D_rep, M)

        f_rep_add = np.sum(h_rep * p.rep_w[:, :, None], axis=1)
        h_rep_masked = np.where(p.rep_mask[:, :, None] > 0.5, h_rep, 1.0)
        f_rep_mul = np.prod(h_rep_masked, axis=1)
        f_rep = p.rep_blend * f_rep_add + (1.0 - p.rep_blend) * f_rep_mul
        f_rep = np.where(p.has_rep[:, None], f_rep, 1.0)
    else:
        f_rep = np.ones((N, M), dtype=np.float64)

    return np.asarray(f_act * f_rep, dtype=np.float64)


def _integrate_rk2(
    X0: npt.NDArray[np.float64],
    p: HillGraphParams,
    alpha_mat: npt.NDArray[np.float64],
    basal_mat: npt.NDArray[np.float64],
    decay_mat: npt.NDArray[np.float64],
    dt: float = 0.25,
    n_steps: int = 45,
    tol: float = 1e-4,
) -> npt.NDArray[np.float64]:
    """Vectorized Heun (RK2) integration to steady state over (N, M)."""
    X = X0.copy()
    for step in range(n_steps):
        g1 = _hill_regulatory_rate(X, p)
        dx1 = alpha_mat * (basal_mat + (1.0 - basal_mat) * g1) - decay_mat * X
        X_mid = np.clip(X + dt * dx1, 0.0, 20.0)
        g2 = _hill_regulatory_rate(X_mid, p)
        dx2 = alpha_mat * (basal_mat + (1.0 - basal_mat) * g2) - decay_mat * X_mid
        delta = 0.5 * dt * (dx1 + dx2)
        X = np.clip(X + delta, 0.0, 20.0)
        if step >= 12 and step % 4 == 0:
            if float(np.max(np.abs(delta))) < tol:
                break
    return X


def simulate_hill_mf(
    p: HillGraphParams,
    rng: np.random.Generator,
    n_samples: int | None = None,
) -> tuple[npt.NDArray[np.float64], None]:
    """Regime A: Multifactorial steady-state perturbations (DREAM4 MF-like), P=None."""
    N = p.A.shape[0]
    if n_samples is None:
        m_lo = max(10, N)
        m_hi = min(200, max(60, 2 * N))
        M = int(rng.integers(m_lo, m_hi + 1))
    else:
        M = int(n_samples)

    # Perturb transcription/basal parameters across samples
    sigma_mf = float(rng.uniform(0.25, 0.55))
    frac_pert = float(rng.uniform(0.33, 1.0))
    pert_mask = (rng.random((N, M)) < frac_pert).astype(np.float64)
    alpha_scale = np.clip(
        1.0 + pert_mask * rng.normal(0.0, sigma_mf, size=(N, M)), 0.05, 2.5
    )
    alpha_mat = p.alpha * alpha_scale

    basal_pert = np.clip(
        p.basal + pert_mask * rng.normal(0.0, 0.12, size=(N, M)),
        0.01,
        1.0,
    )
    decay_mat = np.broadcast_to(p.decay, (N, M))

    X0 = rng.uniform(0.2, 0.8, size=(N, M))
    X_ss = _integrate_rk2(X0, p, alpha_mat, basal_pert, decay_mat, dt=0.25, n_steps=45)

    # Measurement noise (Gaussian + multiplicative log-normal)
    sigma_meas = float(rng.uniform(0.01, 0.07))
    noise = rng.normal(0.0, sigma_meas, size=(N, M)) + X_ss * rng.normal(
        0.0, sigma_meas * 0.5, size=(N, M)
    )
    Y = np.clip(X_ss + noise, 0.0, 20.0)
    return Y, None


def simulate_hill_kokd(
    p: HillGraphParams,
    rng: np.random.Generator,
    provide_p: bool | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64] | None]:
    """Regime B: Wild-type steady state + KO/KD perturbations (DREAM4 KO+KD-like)."""
    N = p.A.shape[0]
    # 1. Wild-type steady state
    X_wt0 = np.full((N, 1), 0.5, dtype=np.float64)
    X_wt = _integrate_rk2(X_wt0, p, p.alpha, p.basal, p.decay, dt=0.25, n_steps=50)

    # 2. Choose KO+KD (65%), KO-only (20%), or KD-only (15%)
    u = float(rng.random())
    if u < 0.65:
        mode = "kokd"
        M = 2 * N
    elif u < 0.85:
        mode = "ko"
        M = N
    else:
        mode = "kd"
        M = N

    alpha_mat = np.repeat(p.alpha, M, axis=1)
    basal_mat = np.repeat(p.basal, M, axis=1)
    decay_mat = np.repeat(p.decay, M, axis=1)
    P_full = np.zeros((N, M), dtype=np.float64)

    idx = np.arange(N)
    if mode == "kokd":
        alpha_mat[idx, idx] = 0.0
        P_full[idx, idx] = -1.0
        alpha_mat[idx, N + idx] = 0.5 * p.alpha[idx, 0]
        P_full[idx, N + idx] = -0.5
    elif mode == "ko":
        alpha_mat[idx, idx] = 0.0
        P_full[idx, idx] = -1.0
    else:
        alpha_mat[idx, idx] = 0.5 * p.alpha[idx, 0]
        P_full[idx, idx] = -0.5

    # Integrate from WT to perturbed steady states
    X0 = np.repeat(X_wt, M, axis=1)
    X_pert = _integrate_rk2(X0, p, alpha_mat, basal_mat, decay_mat, dt=0.25, n_steps=45)

    # Measurement noise on both WT and perturbed
    sigma_meas = float(rng.uniform(0.01, 0.05))
    X_pert_noisy = np.clip(
        X_pert
        + rng.normal(0.0, sigma_meas, size=(N, M))
        + X_pert * rng.normal(0.0, sigma_meas * 0.5, size=(N, M)),
        0.0,
        20.0,
    )
    X_wt_noisy = np.clip(
        X_wt + rng.normal(0.0, sigma_meas * 0.5, size=(N, 1)),
        0.0,
        20.0,
    )

    # Representation: 45% WT-centered diff, 35% log2 fold-change, 20% raw perturbed
    r = float(rng.random())
    if r < 0.45:
        Y = X_pert_noisy - X_wt_noisy
    elif r < 0.80:
        eps = 0.05
        Y = np.log2((X_pert_noisy + eps) / (X_wt_noisy + eps))
    else:
        Y = X_pert_noisy

    use_p = bool(rng.random() < 0.5) if provide_p is None else bool(provide_p)
    return Y, (P_full if use_p else None)


def simulate_hill_sc(
    p: HillGraphParams,
    rng: np.random.Generator,
    n_samples: int | None = None,
) -> tuple[npt.NDArray[np.float64], None]:
    """Regime C: Stochastic Euler-Maruyama SDE single-cell rollouts (BoolODE/SERGIO-like), P=None."""
    N = p.A.shape[0]
    M = int(rng.integers(60, 251)) if n_samples is None else int(n_samples)

    # Cell-level kinetic heterogeneity + random initial states
    cell_het = float(rng.uniform(0.08, 0.25))
    alpha_mat = p.alpha * np.clip(
        1.0 + rng.normal(0.0, cell_het, size=(N, M)), 0.2, 2.5
    )
    basal_mat = np.broadcast_to(p.basal, (N, M))
    decay_mat = np.broadcast_to(p.decay, (N, M))

    X = rng.uniform(0.05, 1.0, size=(N, M))
    sigma_sde = float(rng.uniform(0.15, 0.45))
    dt = 0.2
    sqrt_dt = np.sqrt(dt)
    n_steps = 40

    # Sample either late steady-state or pseudotime snapshots across the rollout
    snapshot_mode = bool(rng.random() < 0.5)
    if snapshot_mode:
        sample_steps = rng.integers(10, n_steps, size=M)
        X_out = np.empty((N, M), dtype=np.float64)
        captured = np.zeros(M, dtype=bool)
    else:
        sample_steps = None
        X_out = X
        captured = None

    for step in range(n_steps):
        g = _hill_regulatory_rate(X, p)
        drift = alpha_mat * (basal_mat + (1.0 - basal_mat) * g) - decay_mat * X
        diff = (
            sigma_sde
            * sqrt_dt
            * np.sqrt(np.maximum(X, 0.0) + 0.05)
            * rng.normal(0.0, 1.0, size=(N, M))
        )
        X = np.clip(X + dt * drift + diff, 0.0, 20.0)
        if snapshot_mode and sample_steps is not None and captured is not None:
            hit = sample_steps == step
            if np.any(hit):
                X_out[:, hit] = X[:, hit]
                captured[hit] = True

    if snapshot_mode and captured is not None and not np.all(captured):
        X_out[:, ~captured] = X[:, ~captured]
    elif not snapshot_mode:
        X_out = X

    # Observation model: 35% continuous SDE, 40% count+dropout+log1p, 25% raw count+dropout
    obs = float(rng.random())
    if obs < 0.35:
        sigma_meas = float(rng.uniform(0.01, 0.06))
        Y = np.clip(X_out + rng.normal(0.0, sigma_meas, size=(N, M)), 0.0, 20.0)
    else:
        # Scale to expected UMI/read counts with cell library-size variation
        lib_scale = rng.lognormal(
            mean=np.log(float(rng.uniform(15.0, 120.0))), sigma=0.4, size=(1, M)
        )
        lam = np.clip(X_out * lib_scale, 0.0, 1e5)
        # Negative-binomial overdispersion via Gamma-Poisson mixture
        disp = float(rng.uniform(0.2, 1.5))
        shape = 1.0 / disp
        gamma_rate = rng.gamma(shape=shape, scale=lam / shape)
        counts = rng.poisson(np.clip(gamma_rate, 0.0, 1e5)).astype(np.float64)

        # Logistic technical dropout (lower expression -> higher dropout)
        drop_mid = float(rng.uniform(0.15, 0.55))
        drop_prob = 1.0 / (1.0 + np.exp(4.0 * (X_out - drop_mid)))
        drop_mask = rng.random((N, M)) < (drop_prob * float(rng.uniform(0.3, 0.75)))
        counts[drop_mask] = 0.0

        if obs < 0.75:
            Y = np.log1p(counts)
        else:
            Y = counts

    return Y, None


def generate_developmental_graph(
    n_nodes: int,
    rng: np.random.Generator,
    topology: str | None = None,
) -> tuple[npt.NDArray[np.float32], str]:
    """Generate strictly synthetic developmental GRN motifs for trajectory SDEs.

    Convention: A[i, j] is directed edge j -> i (row=target, col=regulator),
    diagonal is 0, positive=activation, negative=repression.
    """
    topo = topology if topology is not None else str(rng.choice(TRAJ_TOPOLOGIES))
    if topo in ("hub_tf", "modular"):
        return generate_hill_graph(n_nodes, rng, topology=topo)

    adj = np.zeros((n_nodes, n_nodes), dtype=np.float32)  # signed directly
    perm = rng.permutation(n_nodes)

    def _add_edge(target: int, reg: int, sign: float) -> None:
        if target != reg and adj[target, reg] == 0.0:
            mag = float(rng.uniform(0.6, 1.5))
            adj[target, reg] = float(sign * mag)

    if topo == "cascade_branch":
        # Linear / branching developmental cascade with cross-branch mutual inhibition & FFLs
        n_branches = int(rng.choice([2, 3])) if n_nodes >= 7 else 2
        n_stem = max(1, min(3, n_nodes // 4))
        stem = perm[:n_stem]
        rest = perm[n_stem:]
        # Stem cascade
        for k in range(n_stem - 1):
            _add_edge(int(stem[k + 1]), int(stem[k]), 1.0)
        # Split rest into branches
        branches = np.array_split(rest, n_branches)
        branch_heads = []
        for b in branches:
            if len(b) == 0:
                continue
            head = int(b[0])
            branch_heads.append(head)
            _add_edge(head, int(stem[-1]), 1.0)
            for k in range(len(b) - 1):
                sign = 1.0 if rng.random() < 0.8 else -1.0
                _add_edge(int(b[k + 1]), int(b[k]), sign)
                if k + 2 < len(b) and rng.random() < 0.45:
                    # Feed-forward loop
                    _add_edge(
                        int(b[k + 2]), int(b[k]), 1.0 if rng.random() < 0.7 else -1.0
                    )
        # Mutual repression between branch heads (bifurcation switch)
        for a_idx in range(len(branch_heads)):
            for b_idx in range(a_idx + 1, len(branch_heads)):
                _add_edge(branch_heads[a_idx], branch_heads[b_idx], -1.0)
                _add_edge(branch_heads[b_idx], branch_heads[a_idx], -1.0)
        # Add sparse extra cross-edges / feedback for realism
        extra_target = max(1, int(round(n_nodes * float(rng.uniform(0.3, 0.9)))))
        for _ in range(extra_target * 3):
            if int(np.count_nonzero(adj)) >= int(n_nodes * 2.5):
                break
            i = int(rng.integers(0, n_nodes))
            j = int(rng.integers(0, n_nodes))
            if i != j and adj[i, j] == 0.0:
                _add_edge(i, j, 1.0 if rng.random() < 0.6 else -1.0)

    elif topo == "toggle_multistable":
        # Multistable fate-decision core (2 to 4 mutually repressing master TFs) + downstream modules
        n_core = int(rng.integers(2, min(5, max(3, n_nodes // 2 + 1))))
        core = perm[:n_core]
        # Mutual repression among core TFs
        for a_idx in range(n_core):
            for b_idx in range(n_core):
                if a_idx != b_idx and (n_core <= 3 or rng.random() < 0.75):
                    _add_edge(int(core[a_idx]), int(core[b_idx]), -1.0)
        # Downstream lineage genes driven by core TFs + intra-module cascades
        downstream = perm[n_core:]
        modules = np.array_split(downstream, n_core)
        for c_idx, mod in enumerate(modules):
            master = int(core[c_idx])
            for k, g in enumerate(mod):
                g_int = int(g)
                _add_edge(g_int, master, 1.0 if rng.random() < 0.85 else -1.0)
                if k > 0 and rng.random() < 0.6:
                    _add_edge(
                        g_int, int(mod[k - 1]), 1.0 if rng.random() < 0.75 else -1.0
                    )
                # Occasional repression from rival master TF
                if rng.random() < 0.35:
                    rival = int(core[(c_idx + 1) % n_core])
                    _add_edge(g_int, rival, -1.0)
            # Positive feedback from a downstream gene back to its master TF (stabilizes attractor)
            if len(mod) > 0 and rng.random() < 0.6:
                _add_edge(master, int(mod[0]), 1.0)

    elif topo == "oscillator_cycle":
        # Directed feedback cycle / repressilator-like core + downstream branches
        cycle_len = int(rng.integers(3, min(n_nodes + 1, max(4, min(8, n_nodes + 1)))))
        cyc = perm[:cycle_len]
        # Ensure odd number of repressive edges around the cycle for oscillatory dynamics
        n_rep_cyc = int(rng.choice([1, 3])) if cycle_len >= 3 else 1
        n_rep_cyc = min(n_rep_cyc, cycle_len)
        if n_rep_cyc % 2 == 0:
            n_rep_cyc = max(1, n_rep_cyc - 1)
        rep_pos = set(
            int(x) for x in rng.choice(cycle_len, size=n_rep_cyc, replace=False)
        )
        for k in range(cycle_len):
            reg = int(cyc[k])
            tgt = int(cyc[(k + 1) % cycle_len])
            _add_edge(tgt, reg, -1.0 if k in rep_pos else 1.0)
        # Attach remaining nodes as downstream targets / secondary loops
        rest = perm[cycle_len:]
        for idx_r, g in enumerate(rest):
            g_int = int(g)
            parent = (
                int(cyc[idx_r % cycle_len])
                if rng.random() < 0.65
                else int(perm[int(rng.integers(0, cycle_len + idx_r))])
            )
            _add_edge(g_int, parent, 1.0 if rng.random() < 0.65 else -1.0)
            if rng.random() < 0.4:
                parent2 = int(perm[int(rng.integers(0, cycle_len + idx_r))])
                _add_edge(g_int, parent2, 1.0 if rng.random() < 0.55 else -1.0)

    else:  # dense_motif
        # Denser small-network regulatory graph (0.15-0.40 for N<=20, sparser for larger N)
        if n_nodes <= 20:
            density = float(rng.uniform(0.15, 0.40))
        elif n_nodes <= 35:
            density = float(rng.uniform(0.08, 0.20))
        else:
            density = float(rng.uniform(0.04, 0.12))
        target_edges = max(n_nodes, int(round(density * n_nodes * (n_nodes - 1))))
        max_in = (
            min(n_nodes - 1, max(4, int(round(n_nodes * 0.45)))) if n_nodes <= 20 else 6
        )
        in_deg = np.zeros(n_nodes, dtype=np.int32)
        p_rep = float(rng.uniform(0.35, 0.55))
        for _ in range(target_edges * 5):
            if int(np.count_nonzero(adj)) >= target_edges:
                break
            i = int(rng.integers(0, n_nodes))
            j = int(rng.integers(0, n_nodes))
            if i != j and adj[i, j] == 0.0 and in_deg[i] < max_in:
                _add_edge(i, j, -1.0 if rng.random() < p_rep else 1.0)
                in_deg[i] += 1

    np.fill_diagonal(adj, 0.0)
    # Guarantee at least n_nodes - 1 edges
    if int(np.count_nonzero(adj)) < max(2, n_nodes - 1):
        for k in range(n_nodes - 1):
            _add_edge(
                int(perm[k + 1]), int(perm[k]), 1.0 if rng.random() < 0.6 else -1.0
            )
    return adj, topo


def simulate_hill_sc_traj(
    p: HillGraphParams,
    rng: np.random.Generator,
    n_samples: int | None = None,
) -> tuple[npt.NDArray[np.float64], None]:
    """Regime D: Unperturbed developmental trajectory & multistable Hill SDE rollouts, P=None."""
    N = p.A.shape[0]
    if n_samples is None:
        m_hi = 385 if N <= 25 else 257
        M = int(rng.integers(100, m_hi))
    else:
        M = int(n_samples)

    # Cell-level kinetic heterogeneity
    cell_het = float(rng.uniform(0.05, 0.22))
    alpha_mat = p.alpha * np.clip(
        1.0 + rng.normal(0.0, cell_het, size=(N, M)), 0.25, 2.5
    )
    basal_mat = np.broadcast_to(p.basal, (N, M))
    decay_mat = p.decay * np.clip(
        1.0 + rng.normal(0.0, cell_het * 0.5, size=(N, M)), 0.4, 2.0
    )

    # Initial states: 60% shared progenitor-like + noise, 40% dispersed multi-basin
    if rng.random() < 0.60:
        x_base = rng.uniform(0.02, 0.20, size=(N, 1))
        # Activate root genes (no regulators) or 1-3 random upstream TFs
        roots = np.where(~p.has_act & ~p.has_rep)[0]
        if len(roots) > 0:
            x_base[roots, 0] = rng.uniform(0.7, 1.3, size=len(roots))
        else:
            n_init_on = int(rng.integers(1, min(4, N) + 1))
            init_on = rng.choice(N, size=n_init_on, replace=False)
            x_base[init_on, 0] = rng.uniform(0.6, 1.3, size=n_init_on)
        X = np.clip(
            x_base + rng.normal(0.0, float(rng.uniform(0.08, 0.25)), size=(N, M)),
            0.0,
            3.0,
        )
    else:
        X = rng.uniform(0.02, 1.25, size=(N, M))

    sigma_sde = float(rng.uniform(0.12, 0.40))
    dt = 0.15
    sqrt_dt = np.sqrt(dt)
    n_steps = 80

    # Pseudotime sampling across early, transient bifurcation, and late multistable attractors
    if rng.random() < 0.60:
        sample_steps = rng.integers(3, n_steps, size=M)
    else:
        # Mix of early-transient + late attractors
        n_early = M // 3
        s_early = rng.integers(3, n_steps // 2, size=n_early)
        s_late = rng.integers(n_steps // 2, n_steps, size=M - n_early)
        sample_steps = np.concatenate([s_early, s_late])
        rng.shuffle(sample_steps)

    X_out = np.empty((N, M), dtype=np.float64)
    captured = np.zeros(M, dtype=bool)

    for step in range(n_steps):
        g = _hill_regulatory_rate(X, p)
        drift = alpha_mat * (basal_mat + (1.0 - basal_mat) * g) - decay_mat * X
        diff = (
            sigma_sde
            * sqrt_dt
            * np.sqrt(np.maximum(X, 0.0) + 0.04)
            * rng.normal(0.0, 1.0, size=(N, M))
        )
        X = np.clip(X + dt * drift + diff, 0.0, 20.0)
        hit = sample_steps == step
        if np.any(hit):
            X_out[:, hit] = X[:, hit]
            captured[hit] = True

    if not np.all(captured):
        X_out[:, ~captured] = X[:, ~captured]

    # Observation model:
    # 45% continuous log-expression / clean SDE (BoolODE-like),
    # 35% NB counts + logistic dropout + library scaling + log1p,
    # 20% raw NB counts + dropout
    obs = float(rng.random())
    if obs < 0.25:
        sigma_meas = float(rng.uniform(0.005, 0.05))
        Y = np.clip(X_out + rng.normal(0.0, sigma_meas, size=(N, M)), 0.0, 20.0)
    elif obs < 0.45:
        scale = float(rng.uniform(2.0, 20.0))
        sigma_meas = float(rng.uniform(0.005, 0.05))
        Y = np.log1p(
            np.clip(
                X_out * scale + rng.normal(0.0, sigma_meas * scale, size=(N, M)),
                0.0,
                1e4,
            )
        )
    else:
        lib_scale = rng.lognormal(
            mean=np.log(float(rng.uniform(15.0, 120.0))), sigma=0.45, size=(1, M)
        )
        lam = np.clip(X_out * lib_scale, 0.0, 1e5)
        disp = float(rng.uniform(0.2, 1.8))
        shape = 1.0 / disp
        gamma_rate = rng.gamma(shape=shape, scale=lam / shape)
        counts = rng.poisson(np.clip(gamma_rate, 0.0, 1e5)).astype(np.float64)

        drop_mid = float(rng.uniform(0.15, 0.60))
        drop_prob = 1.0 / (1.0 + np.exp(4.0 * (X_out - drop_mid)))
        drop_mask = rng.random((N, M)) < (drop_prob * float(rng.uniform(0.25, 0.75)))
        counts[drop_mask] = 0.0

        if obs < 0.80:
            # Library-size normalized log1p (half raw log1p, half CPM-like scaled log1p)
            if rng.random() < 0.5:
                col_sum = np.maximum(counts.sum(axis=0, keepdims=True), 1.0)
                med = float(np.median(col_sum))
                Y = np.log1p(counts * (med / col_sum))
            else:
                Y = np.log1p(counts)
        else:
            Y = counts

    return Y, None


def simulate_hill_example(
    rng: np.random.Generator,
    *,
    n_nodes: int,
    regime: HillRegime,
    topology: str | None = None,
    provide_p: bool | None = None,
    n_samples: int | None = None,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64] | None,
    npt.NDArray[np.float32],
    str,
]:
    """Generate (Y, P, A, topology) for one Hill-kinetics synthetic network."""
    if regime == "hill_sc_traj":
        A, topo = generate_developmental_graph(n_nodes, rng, topology=topology)
        params = build_hill_params(A, topo, rng, steep_hill=True)
        Y, P = simulate_hill_sc_traj(params, rng, n_samples=n_samples)
    else:
        A, topo = generate_hill_graph(n_nodes, rng, topology=topology)
        params = build_hill_params(A, topo, rng)
        if regime == "hill_mf":
            Y, P = simulate_hill_mf(params, rng, n_samples=n_samples)
        elif regime == "hill_kokd":
            Y, P = simulate_hill_kokd(params, rng, provide_p=provide_p)
        elif regime == "hill_sc":
            Y, P = simulate_hill_sc(params, rng, n_samples=n_samples)
        else:
            raise ValueError(f"Unknown Hill regime: {regime}")

    Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
    if P is not None:
        P = np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
    return Y, P, A, topo
