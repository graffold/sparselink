"""Richer independent single-cell GRN simulator.

Features (independent of BoolODE and GeneNetWeaver):
1. Combinatorial AND / OR / DNF (AND-OR) cis-regulatory logic for activators & repressors.
2. Two-state telegraph transcriptional bursting (stochastic promoter ON/OFF switching).
3. Realistic scRNA-seq count observation model with library-size variation, NB noise,
   and expression-dependent technical count dropout.
4. Cell counts M up to 2,000, with strictly bounded, float32-safe numeric ranges.

Orientation convention:
  A[target, regulator] (row i = target gene i, col j = regulator gene j), zero diagonal.
  Y has shape (N, M) = (genes, cells).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from sparselink.avici_grn.hill_sim import generate_developmental_graph

RicherTopology = Literal[
    "ffl_motif",
    "modular_fate",
    "scale_free_tf",
    "developmental",
    "small_world_dag",
]

# Gate codes for vectorized evaluation
ACT_NONE = 0
ACT_SINGLE = 1
ACT_AND = 2
ACT_OR = 3
ACT_AND_OR = 4

REP_NONE = 0
REP_SINGLE = 1
REP_OR_VETO = 2  # any single repressor shuts down gene: prod_r h_rep_r
REP_AND_COOP = 3  # cooperative repression: 1 - prod_r (1 - h_rep_r)

AR_VETO = 0  # f_act * f_rep
AR_COMPETITIVE = 1  # f_act / (1 + c_rep * (1 - f_rep))


@dataclass
class RicherSCParams:
    A: npt.NDArray[np.float32]  # (N, N) signed adjacency A[target, regulator]
    topology: str

    # Activator padded tables (N, D_act)
    act_idx: npt.NDArray[np.int64]
    act_mask: npt.NDArray[np.float64]
    act_h: npt.NDArray[np.float64]
    act_k: npt.NDArray[np.float64]
    act_mod: npt.NDArray[np.int64]  # module id (0 or 1) for AND_OR DNF gates
    act_gate: npt.NDArray[np.int64]  # (N,) ACT_* code
    has_act: npt.NDArray[np.bool_]  # (N,)

    # Repressor padded tables (N, D_rep)
    rep_idx: npt.NDArray[np.int64]
    rep_mask: npt.NDArray[np.float64]
    rep_h: npt.NDArray[np.float64]
    rep_k: npt.NDArray[np.float64]
    rep_gate: npt.NDArray[np.int64]  # (N,) REP_* code
    has_rep: npt.NDArray[np.bool_]  # (N,)

    # Activator-repressor interaction
    ar_mode: npt.NDArray[np.int64]  # (N,) AR_* code
    ar_comp_strength: npt.NDArray[np.float64]  # (N, 1)

    # Telegraph transcriptional bursting kinetics
    gamma: npt.NDArray[np.float64]  # (N, 1) mRNA decay rate
    k_syn: npt.NDArray[np.float64]  # (N, 1) ON-state transcription rate
    k_off: npt.NDArray[np.float64]  # (N, 1) promoter OFF switching rate
    k_on_max: npt.NDArray[np.float64]  # (N, 1) regulated max ON switching rate
    k_on_basal: npt.NDArray[np.float64]  # (N, 1) basal ON switching rate
    burst_regime: str


def _random_sign(rng: np.random.Generator, p_act: float = 0.65) -> float:
    return 1.0 if rng.random() < p_act else -1.0


def generate_richer_graph(
    n_nodes: int,
    rng: np.random.Generator,
    topology: str | None = None,
) -> tuple[npt.NDArray[np.float32], str]:
    """Generate a signed directed GRN A[target, regulator] with combinatorial motifs."""
    N = int(n_nodes)
    if topology is None:
        topology = str(
            rng.choice(
                [
                    "ffl_motif",
                    "modular_fate",
                    "scale_free_tf",
                    "developmental",
                    "small_world_dag",
                ],
                p=[0.25, 0.25, 0.20, 0.20, 0.10],
            )
        )

    if topology == "developmental":
        return generate_developmental_graph(N, rng)

    A = np.zeros((N, N), dtype=np.float32)

    if topology == "ffl_motif":
        # Layered DAG with enriched feed-forward loops (A -> B -> C and A -> C)
        perm = rng.permutation(N)
        n_layers = min(max(3, int(np.sqrt(N))), N)
        layers = [list(x) for x in np.array_split(perm, n_layers) if len(x) > 0]
        # Connect adjacent and skip layers to create FFLs and multi-input targets
        for li in range(1, len(layers)):
            upstream = [u for prev in layers[:li] for u in prev]
            prev_layer = layers[li - 1]
            for tgt in layers[li]:
                # Ensure 2-3 regulators where possible so AND/OR gates are common
                max_in = min(len(upstream), 4)
                min_in = min(len(upstream), 2 if rng.random() < 0.75 else 1)
                k_in = int(rng.integers(min_in, max_in + 1))
                # Bias first parent to prev_layer, others to any upstream (creates FFLs)
                chosen: list[int] = [int(rng.choice(prev_layer))]
                rem = [u for u in upstream if u != chosen[0]]
                if k_in > 1 and rem:
                    extra = rng.choice(rem, size=min(k_in - 1, len(rem)), replace=False)
                    chosen.extend(int(u) for u in extra)
                for src in chosen:
                    A[tgt, src] = _random_sign(rng, p_act=0.68)
        # Add 1-2 optional feedback edges for richer dynamics
        if N >= 6 and rng.random() < 0.45:
            n_fb = int(rng.integers(1, min(3, N // 3) + 1))
            for _ in range(n_fb):
                i, j = int(rng.integers(0, N)), int(rng.integers(0, N))
                if i != j and A[i, j] == 0.0:
                    A[i, j] = -1.0 if rng.random() < 0.75 else 1.0

    elif topology == "modular_fate":
        # 2 to 4 lineage modules with cross-repressive master switches
        n_mod = 2 if N < 12 else int(rng.integers(2, min(5, N // 3 + 1)))
        perm = rng.permutation(N)
        mods = [list(x) for x in np.array_split(perm, n_mod) if len(x) > 0]
        leaders = [m[0] for m in mods]
        # Mutual repression among module leaders (fate switches)
        for a in range(len(leaders)):
            for b in range(a + 1, len(leaders)):
                if rng.random() < 0.85:
                    A[leaders[a], leaders[b]] = -1.0
                    A[leaders[b], leaders[a]] = -1.0
        # Within each module: leader + early TFs drive downstream targets combinatorially
        for m in mods:
            if len(m) < 2:
                continue
            for idx in range(1, len(m)):
                tgt = m[idx]
                cands = m[:idx]
                k_in = int(rng.integers(1, min(len(cands), 3) + 1))
                srcs = rng.choice(cands, size=k_in, replace=False)
                for s in srcs:
                    A[tgt, int(s)] = _random_sign(rng, p_act=0.78)
                # Occasional cross-module repression onto downstream targets
                if len(leaders) > 1 and rng.random() < 0.30:
                    other_leaders = [leader for leader in leaders if leader != m[0]]
                    A[tgt, int(rng.choice(other_leaders))] = -1.0

    elif topology == "scale_free_tf":
        # Hub TFs regulating targets combinatorially
        n_tf = max(2, min(N - 1, int(round(N * float(rng.uniform(0.22, 0.40))))))
        perm = rng.permutation(N)
        tfs = perm[:n_tf]
        # TF-TF regulatory backbone (mostly DAG + occasional mutual repression)
        for idx in range(1, n_tf):
            tgt = int(tfs[idx])
            k_in = int(rng.integers(1, min(idx, 3) + 1))
            srcs = rng.choice(tfs[:idx], size=k_in, replace=False)
            for s in srcs:
                A[tgt, int(s)] = _random_sign(rng, p_act=0.60)
        if n_tf >= 3 and rng.random() < 0.55:
            a, b = rng.choice(tfs, size=2, replace=False)
            A[int(a), int(b)] = -1.0
            A[int(b), int(a)] = -1.0
        # Heavy-tailed TF weights for target genes
        tf_weights = rng.pareto(1.6, size=n_tf) + 0.5
        tf_probs = tf_weights / tf_weights.sum()
        for tgt in perm[n_tf:]:
            k_in = (
                int(rng.integers(min(2, n_tf), min(4, n_tf) + 1))
                if rng.random() < 0.75
                else 1
            )
            srcs = rng.choice(tfs, size=k_in, replace=False, p=tf_probs)
            for s in srcs:
                A[int(tgt), int(s)] = _random_sign(rng, p_act=0.68)

    else:  # small_world_dag
        perm = rng.permutation(N)
        avg_deg = float(rng.uniform(1.6, 2.8))
        p_edge = min(0.5, avg_deg / max(N - 1, 1))
        for idx in range(1, N):
            tgt = int(perm[idx])
            # Local + random upstream links
            upstream_idx = perm[:idx]
            n_try = max(
                1,
                min(
                    4,
                    int(rng.binomial(len(upstream_idx), p_edge))
                    + (1 if rng.random() < 0.6 else 0),
                ),
            )
            n_try = min(n_try, len(upstream_idx))
            srcs = rng.choice(upstream_idx, size=n_try, replace=False)
            for s in srcs:
                A[tgt, int(s)] = _random_sign(rng, p_act=0.65)
        if N >= 5 and rng.random() < 0.35:
            i, j = rng.choice(N, size=2, replace=False)
            A[int(i), int(j)] = -1.0

    np.fill_diagonal(A, 0.0)
    # Guarantee at least one edge
    if not np.any(A != 0.0):
        A[1, 0] = 1.0

    # Cap max in-degree to 6 for fast padded tensor evaluation
    for i in range(N):
        nz = np.where(A[i] != 0.0)[0]
        if len(nz) > 6:
            drop = rng.choice(nz, size=len(nz) - 6, replace=False)
            A[i, drop] = 0.0

    return A, topology


def build_richer_params(
    A: npt.NDArray[np.float32],
    topology: str,
    rng: np.random.Generator,
    burst_regime: str | None = None,
) -> RicherSCParams:
    """Build combinatorial AND/OR logic + telegraph bursting parameters for graph A."""
    N = A.shape[0]
    act_lists = [np.where(A[i] > 0.0)[0] for i in range(N)]
    rep_lists = [np.where(A[i] < 0.0)[0] for i in range(N)]
    d_act = max((len(x) for x in act_lists), default=0)
    d_rep = max((len(x) for x in rep_lists), default=0)
    d_act_pad = max(d_act, 1)
    d_rep_pad = max(d_rep, 1)

    act_idx = np.zeros((N, d_act_pad), dtype=np.int64)
    act_mask = np.zeros((N, d_act_pad), dtype=np.float64)
    act_h = np.ones((N, d_act_pad), dtype=np.float64)
    act_k = np.ones((N, d_act_pad), dtype=np.float64)
    act_mod = np.zeros((N, d_act_pad), dtype=np.int64)
    act_gate = np.zeros(N, dtype=np.int64)
    has_act = np.zeros(N, dtype=bool)

    rep_idx = np.zeros((N, d_rep_pad), dtype=np.int64)
    rep_mask = np.zeros((N, d_rep_pad), dtype=np.float64)
    rep_h = np.ones((N, d_rep_pad), dtype=np.float64)
    rep_k = np.ones((N, d_rep_pad), dtype=np.float64)
    rep_gate = np.zeros(N, dtype=np.int64)
    has_rep = np.zeros(N, dtype=bool)

    # Bursting kinetics (bounded equilibrium X_on = k_syn / gamma in [1.8, 4.5])
    if burst_regime is None:
        burst_regime = str(
            rng.choice(
                ["high_burst", "moderate_burst", "low_burst"], p=[0.40, 0.40, 0.20]
            )
        )
    gamma = rng.uniform(0.45, 1.35, size=(N, 1))
    x_eq_on = rng.uniform(1.8, 4.5, size=(N, 1))
    k_syn = gamma * x_eq_on

    if burst_regime == "high_burst":
        k_off = gamma * rng.uniform(0.4, 1.4, size=(N, 1))
        k_on_max = k_off * rng.uniform(0.6, 2.2, size=(N, 1))
    elif burst_regime == "moderate_burst":
        k_off = gamma * rng.uniform(1.5, 4.0, size=(N, 1))
        k_on_max = k_off * rng.uniform(0.9, 3.0, size=(N, 1))
    else:  # low_burst
        k_off = gamma * rng.uniform(5.0, 12.0, size=(N, 1))
        k_on_max = k_off * rng.uniform(1.2, 4.0, size=(N, 1))

    basal_frac = rng.uniform(0.015, 0.12, size=(N, 1))
    k_on_basal = k_off * basal_frac

    # Calibrate Hill half-max K to each regulator's typical active expression scale
    reg_mid = (x_eq_on[:, 0] * (k_on_max[:, 0] / (k_on_max[:, 0] + k_off[:, 0]))).clip(
        0.5, 3.5
    )

    for i in range(N):
        al = act_lists[i]
        na = len(al)
        if na > 0:
            has_act[i] = True
            act_idx[i, :na] = al
            act_mask[i, :na] = 1.0
            act_h[i, :na] = rng.uniform(1.8, 4.5, size=na)
            act_k[i, :na] = reg_mid[al] * rng.uniform(0.25, 0.75, size=na)
            if na == 1:
                act_gate[i] = ACT_SINGLE
            elif na == 2:
                act_gate[i] = ACT_AND if rng.random() < 0.50 else ACT_OR
            else:
                g_choice = float(rng.random())
                if g_choice < 0.35:
                    act_gate[i] = ACT_AND
                elif g_choice < 0.70:
                    act_gate[i] = ACT_OR
                else:
                    act_gate[i] = ACT_AND_OR
                    # Split into 2 non-empty modules: (mod0 AND ...) OR (mod1 AND ...)
                    split = int(rng.integers(1, na))
                    mods = np.zeros(na, dtype=np.int64)
                    mods[split:] = 1
                    rng.shuffle(mods)
                    act_mod[i, :na] = mods
        else:
            act_gate[i] = ACT_NONE

        rl = rep_lists[i]
        nr = len(rl)
        if nr > 0:
            has_rep[i] = True
            rep_idx[i, :nr] = rl
            rep_mask[i, :nr] = 1.0
            rep_h[i, :nr] = rng.uniform(1.8, 4.5, size=nr)
            rep_k[i, :nr] = reg_mid[rl] * rng.uniform(0.25, 0.75, size=nr)
            if nr == 1:
                rep_gate[i] = REP_SINGLE
            else:
                rep_gate[i] = REP_OR_VETO if rng.random() < 0.55 else REP_AND_COOP
        else:
            rep_gate[i] = REP_NONE

    ar_mode = np.where(rng.random(N) < 0.70, AR_VETO, AR_COMPETITIVE).astype(np.int64)
    ar_comp_strength = rng.uniform(1.5, 4.5, size=(N, 1))

    return RicherSCParams(
        A=A,
        topology=topology,
        act_idx=act_idx,
        act_mask=act_mask,
        act_h=act_h,
        act_k=act_k,
        act_mod=act_mod,
        act_gate=act_gate,
        has_act=has_act,
        rep_idx=rep_idx,
        rep_mask=rep_mask,
        rep_h=rep_h,
        rep_k=rep_k,
        rep_gate=rep_gate,
        has_rep=has_rep,
        ar_mode=ar_mode,
        ar_comp_strength=ar_comp_strength,
        gamma=gamma,
        k_syn=k_syn,
        k_off=k_off,
        k_on_max=k_on_max,
        k_on_basal=k_on_basal,
        burst_regime=burst_regime,
    )


def eval_combinatorial_rate(
    X: npt.NDArray[np.float64],
    p: RicherSCParams,
) -> npt.NDArray[np.float64]:
    """Evaluate combinatorial AND / OR / AND-OR regulatory rate g(X) in [0, 1], shape (N, M)."""
    N, M = X.shape
    X_pos = np.clip(X, 0.0, 25.0)

    # --- Activators ---
    if np.any(p.has_act):
        xr = X_pos[p.act_idx] / np.maximum(p.act_k[:, :, None], 1e-4)
        xr_h = np.power(np.clip(xr, 0.0, 20.0), p.act_h[:, :, None])
        h_act = xr_h / (1.0 + xr_h)  # (N, D_act, M)
        m_act = p.act_mask[:, :, None] > 0.5

        # AND: prod over active slots
        f_and = np.prod(np.where(m_act, h_act, 1.0), axis=1)

        # OR (noisy-OR): 1 - prod(1 - h_act)
        f_or = 1.0 - np.prod(np.where(m_act, 1.0 - h_act, 1.0), axis=1)

        # AND_OR (2-module DNF): (AND mod0) OR (AND mod1)
        m0 = m_act & (p.act_mod[:, :, None] == 0)
        m1 = m_act & (p.act_mod[:, :, None] == 1)
        mod0_and = np.prod(np.where(m0, h_act, 1.0), axis=1)
        mod1_and = np.prod(np.where(m1, h_act, 1.0), axis=1)
        f_and_or = 1.0 - (1.0 - mod0_and) * (1.0 - mod1_and)

        # Select per-gene gate
        g_code = p.act_gate[:, None]
        f_act = np.ones((N, M), dtype=np.float64)
        f_act = np.where((g_code == ACT_SINGLE) | (g_code == ACT_AND), f_and, f_act)
        f_act = np.where(g_code == ACT_OR, f_or, f_act)
        f_act = np.where(g_code == ACT_AND_OR, f_and_or, f_act)
        # Genes with no activators keep f_act = 1.0 (constitutively active unless repressed, or root TF)
        f_act = np.where(p.has_act[:, None], f_act, 1.0)
    else:
        f_act = np.ones((N, M), dtype=np.float64)

    # --- Repressors ---
    if np.any(p.has_rep):
        xr = X_pos[p.rep_idx] / np.maximum(p.rep_k[:, :, None], 1e-4)
        xr_h = np.power(np.clip(xr, 0.0, 20.0), p.rep_h[:, :, None])
        h_rep_pass = 1.0 / (1.0 + xr_h)  # 1 when repressor absent, 0 when high
        h_rep_block = xr_h / (1.0 + xr_h)  # 0 when repressor absent, 1 when high
        m_rep = p.rep_mask[:, :, None] > 0.5

        # OR_VETO: any repressor blocks -> prod(h_rep_pass)
        f_rep_veto = np.prod(np.where(m_rep, h_rep_pass, 1.0), axis=1)
        # AND_COOP: all repressors needed to block -> 1 - prod(h_rep_block)
        f_rep_coop = 1.0 - np.prod(np.where(m_rep, h_rep_block, 1.0), axis=1)

        r_code = p.rep_gate[:, None]
        f_rep = np.ones((N, M), dtype=np.float64)
        f_rep = np.where(
            (r_code == REP_SINGLE) | (r_code == REP_OR_VETO), f_rep_veto, f_rep
        )
        f_rep = np.where(r_code == REP_AND_COOP, f_rep_coop, f_rep)
        f_rep = np.where(p.has_rep[:, None], f_rep, 1.0)
    else:
        f_rep = np.ones((N, M), dtype=np.float64)

    # --- Combine activators and repressors ---
    g_veto = f_act * f_rep
    g_comp = f_act / (1.0 + p.ar_comp_strength * (1.0 - f_rep))
    g = np.where(p.ar_mode[:, None] == AR_VETO, g_veto, g_comp)

    # Root genes (no regulators at all) have moderate constitutive activity
    is_root = (~p.has_act) & (~p.has_rep)
    g = np.where(is_root[:, None], 0.65, g)
    return np.clip(g, 0.0, 1.0)


def simulate_richer_sc(
    p: RicherSCParams,
    rng: np.random.Generator,
    *,
    n_samples: int | None = None,
    enable_bursting: bool = True,
    enable_dropout: bool = True,
    obs_mode: str | None = None,
) -> tuple[npt.NDArray[np.float64], None, dict[str, object]]:
    """Simulate single-cell expression Y (N, M) with combinatorial logic, bursting, and dropout."""
    N = p.A.shape[0]
    if n_samples is None:
        if N <= 25:
            M = int(
                rng.choice(
                    [128, 256, 512, 1000, 1500, 2000],
                    p=[0.15, 0.20, 0.25, 0.20, 0.10, 0.10],
                )
            )
        elif N <= 50:
            M = int(rng.choice([128, 256, 512, 1000], p=[0.20, 0.30, 0.30, 0.20]))
        else:
            M = int(rng.choice([100, 200, 384, 512], p=[0.25, 0.30, 0.25, 0.20]))
    else:
        M = int(n_samples)

    # Cell-level kinetic heterogeneity (extrinsic noise)
    cell_het = float(rng.uniform(0.05, 0.22))
    k_syn_mat = p.k_syn * np.clip(
        1.0 + rng.normal(0.0, cell_het, size=(N, M)), 0.3, 2.2
    )
    gamma_mat = p.gamma * np.clip(
        1.0 + rng.normal(0.0, cell_het * 0.5, size=(N, M)), 0.4, 2.0
    )

    # Initial states: 65% progenitor-like trajectory, 35% dispersed multi-basin
    traj_mode = bool(rng.random() < 0.65)
    roots = np.where((~p.has_act) & (~p.has_rep))[0]
    if traj_mode:
        x_base = rng.uniform(0.02, 0.25, size=(N, 1))
        if len(roots) > 0:
            x_base[roots, 0] = rng.uniform(1.0, 2.8, size=len(roots))
        else:
            n_init = int(rng.integers(1, min(4, N) + 1))
            init_idx = rng.choice(N, size=n_init, replace=False)
            x_base[init_idx, 0] = rng.uniform(1.0, 2.8, size=n_init)
        X = np.clip(
            x_base + rng.normal(0.0, float(rng.uniform(0.08, 0.30)), size=(N, M)),
            0.0,
            5.0,
        )
    else:
        X = rng.uniform(0.02, 2.5, size=(N, M))

    # Initial promoter state S in {0, 1}
    g0 = eval_combinatorial_rate(X, p)
    k_on0 = p.k_on_basal + p.k_on_max * g0
    p_on_init = k_on0 / np.maximum(k_on0 + p.k_off, 1e-6)
    S = (rng.random((N, M)) < p_on_init).astype(np.float64)

    dt = 0.15
    sqrt_dt = np.sqrt(dt)
    n_steps = 80
    decay_fac = np.exp(-gamma_mat * dt)
    one_minus_decay = 1.0 - decay_fac
    sigma_int = (
        float(rng.uniform(0.06, 0.18))
        if enable_bursting
        else float(rng.uniform(0.04, 0.12))
    )

    # Sampling times (pseudotime snapshots vs late steady state)
    if traj_mode:
        if rng.random() < 0.60:
            sample_steps = rng.integers(4, n_steps, size=M)
        else:
            n_early = M // 3
            s_early = rng.integers(4, n_steps // 2, size=n_early)
            s_late = rng.integers(n_steps // 2, n_steps, size=M - n_early)
            sample_steps = np.concatenate([s_early, s_late])
            rng.shuffle(sample_steps)
    else:
        sample_steps = rng.integers(n_steps // 2, n_steps, size=M)

    X_out = np.empty((N, M), dtype=np.float64)
    captured = np.zeros(M, dtype=bool)

    for step in range(n_steps):
        g = eval_combinatorial_rate(X, p)
        k_on = p.k_on_basal + p.k_on_max * g

        if enable_bursting:
            # Exact discrete-time two-state telegraph Markov transitions
            p_01 = 1.0 - np.exp(-k_on * dt)
            p_10 = 1.0 - np.exp(-p.k_off * dt)
            u = rng.random((N, M))
            S = np.where(
                S < 0.5, (u < p_01).astype(np.float64), (u >= p_10).astype(np.float64)
            )
            eff_on = S
        else:
            # Continuous mean-field promoter occupancy (no bursting)
            eff_on = k_on / np.maximum(k_on + p.k_off, 1e-6)

        # Exact exponential integrator step (unconditionally stable, bounded)
        x_target = (k_syn_mat * eff_on) / np.maximum(gamma_mat, 1e-4)
        X_next = X * decay_fac + x_target * one_minus_decay
        noise = (
            sigma_int
            * sqrt_dt
            * np.sqrt(np.maximum(X_next, 0.0) + 0.02)
            * rng.normal(0.0, 1.0, size=(N, M))
        )
        X = np.clip(X_next + noise, 0.0, 25.0)

        hit = sample_steps == step
        if np.any(hit):
            X_out[:, hit] = X[:, hit]
            captured[hit] = True

    if not np.all(captured):
        X_out[:, ~captured] = X[:, ~captured]

    # --- Observation model ---
    if obs_mode is None:
        r = float(rng.random())
        if r < 0.45:
            obs_mode = "umi_norm_log1p"
        elif r < 0.70:
            obs_mode = "umi_raw_log1p"
        elif r < 0.85:
            obs_mode = "umi_counts"
        else:
            obs_mode = "cont_log1p"

    zero_frac_before_drop = float(np.mean(X_out < 1e-3))
    if obs_mode == "cont_log1p":
        scale = float(rng.uniform(3.0, 20.0))
        meas_noise = rng.normal(
            0.0, float(rng.uniform(0.01, 0.06)) * scale, size=(N, M)
        )
        Y = np.log1p(np.clip(X_out * scale + meas_noise, 0.0, 1e4))
        if enable_dropout and rng.random() < 0.40:
            drop_mid = float(rng.uniform(0.2, 1.0))
            p_drop = float(rng.uniform(0.2, 0.5)) / (1.0 + np.exp(3.0 * (Y - drop_mid)))
            Y[rng.random((N, M)) < p_drop] = 0.0
    else:
        # UMI count sampling with cell library size variation
        lib_med = float(rng.uniform(6.0, 80.0))
        lib_sigma = float(rng.uniform(0.25, 0.65))
        lib_scale = rng.lognormal(mean=np.log(lib_med), sigma=lib_sigma, size=(1, M))
        lam = np.clip(X_out * lib_scale, 0.0, 5000.0)

        # Optional NB overdispersion via Gamma-Poisson
        disp = float(rng.uniform(0.0, 0.9))
        if disp > 0.05:
            shape = 1.0 / disp
            # Guard against lam==0 in numpy gamma
            lam_pos = np.maximum(lam, 1e-9)
            rate = np.where(
                lam > 0.0, rng.gamma(shape=shape, scale=lam_pos / shape), 0.0
            )
        else:
            rate = lam
        counts = rng.poisson(np.clip(rate, 0.0, 1e4)).astype(np.float64)
        zero_frac_before_drop = float(np.mean(counts == 0.0))

        # Expression-dependent technical count dropout (adaptive to count scale)
        if enable_dropout:
            log_c = np.log1p(counts)
            pos = log_c[counts > 0.0]
            if pos.size > 0:
                drop_mid = float(np.quantile(pos, float(rng.uniform(0.25, 0.65))))
            else:
                drop_mid = 1.0
            drop_max = float(rng.uniform(0.35, 0.85))
            drop_slope = float(rng.uniform(1.2, 3.0))
            p_drop = drop_max / (1.0 + np.exp(drop_slope * (log_c - drop_mid)))
            counts[rng.random((N, M)) < p_drop] = 0.0

        counts = np.clip(counts, 0.0, 1e5)
        if obs_mode == "umi_norm_log1p":
            col_sum = np.maximum(counts.sum(axis=0, keepdims=True), 1.0)
            med = float(np.median(col_sum))
            Y = np.log1p(counts * (med / col_sum))
        elif obs_mode == "umi_raw_log1p":
            Y = np.log1p(counts)
        else:  # umi_counts
            Y = counts

    Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
    meta: dict[str, object] = {
        "topology": p.topology,
        "burst_regime": p.burst_regime,
        "obs_mode": obs_mode,
        "n_nodes": N,
        "n_samples": M,
        "zero_frac_before_drop": zero_frac_before_drop,
        "zero_frac": float(np.mean(Y == 0.0)),
        "y_max": float(np.max(Y)),
        "n_and_gates": int(np.sum(p.act_gate == ACT_AND)),
        "n_or_gates": int(np.sum(p.act_gate == ACT_OR)),
        "n_and_or_gates": int(np.sum(p.act_gate == ACT_AND_OR)),
        "n_rep_veto": int(np.sum(p.rep_gate == REP_OR_VETO)),
        "n_rep_coop": int(np.sum(p.rep_gate == REP_AND_COOP)),
    }
    return Y, None, meta


def simulate_richer_sc_example(
    rng: np.random.Generator,
    *,
    n_nodes: int,
    topology: str | None = None,
    n_samples: int | None = None,
    burst_regime: str | None = None,
    enable_bursting: bool = True,
    enable_dropout: bool = True,
    obs_mode: str | None = None,
) -> tuple[npt.NDArray[np.float64], None, npt.NDArray[np.float32], dict[str, object]]:
    """Generate one (Y, None, A, meta) example from the richer single-cell simulator."""
    A, topo = generate_richer_graph(n_nodes, rng, topology=topology)
    params = build_richer_params(A, topo, rng, burst_regime=burst_regime)
    Y, P, meta = simulate_richer_sc(
        params,
        rng,
        n_samples=n_samples,
        enable_bursting=enable_bursting,
        enable_dropout=enable_dropout,
        obs_mode=obs_mode,
    )
    return Y, P, A, meta
