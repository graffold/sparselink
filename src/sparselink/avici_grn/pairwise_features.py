"""Permutation-equivariant pairwise-matrix feature stack (N, N, 18) for PairwiseGRNModel.

Orientation convention (matching GeneSPIDER / sparselink / avici_grn):
  Row i = target gene i, Column j = regulator/source gene j.
  E[i, j, :] corresponds to directed edge j -> i (A[i, j]).
  Diagonal E[i, i, :] is strictly 0.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sparselink.avici_grn.edge_priors import compute_edge_priors

PAIRWISE_FEAT_DIM = 18

__all__ = ["PAIRWISE_FEAT_DIM", "compute_pairwise_features"]


def _clr_matrix(mat: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """CLR background correction (row/col positive z-score) on a non-negative (N, N) matrix."""
    N = mat.shape[0]
    if N <= 2:
        return np.zeros((N, N), dtype=np.float64)
    M_off = mat.copy()
    np.fill_diagonal(M_off, 0.0)
    off_count = float(N - 1)

    r_mean = np.sum(M_off, axis=1) / off_count
    r_diff = M_off - r_mean[:, None]
    np.fill_diagonal(r_diff, 0.0)
    r_std = np.sqrt(np.maximum(np.sum(r_diff * r_diff, axis=1) / off_count, 0.0)) + 1e-6

    c_mean = np.sum(M_off, axis=0) / off_count
    c_diff = M_off - c_mean[None, :]
    np.fill_diagonal(c_diff, 0.0)
    c_std = np.sqrt(np.maximum(np.sum(c_diff * c_diff, axis=0) / off_count, 0.0)) + 1e-6

    z_r = np.maximum(0.0, (M_off - r_mean[:, None]) / r_std[:, None])
    z_c = np.maximum(0.0, (M_off - c_mean[None, :]) / c_std[None, :])
    out = np.sqrt(0.5 * (z_r * z_r + z_c * z_c))
    out = np.clip(out / 3.0, 0.0, 5.0)
    np.fill_diagonal(out, 0.0)
    return np.asarray(out, dtype=np.float64)


def compute_pairwise_features(
    Y: npt.NDArray[np.floating],
    P: npt.NDArray[np.floating] | None = None,
    n_bins: int = 8,
) -> npt.NDArray[np.float32]:
    """Compute (N, N, 18) float32 pairwise feature tensor from (Y, P)."""
    Y_arr = np.asarray(Y, dtype=np.float64)
    if Y_arr.ndim != 2:
        raise ValueError(f"Expected 2D Y of shape (N, M), got {Y_arr.shape}")
    N, M = Y_arr.shape
    if N == 0 or M == 0:
        return np.zeros((N, N, PAIRWISE_FEAT_DIM), dtype=np.float32)

    base = compute_edge_priors(Y_arr, P, n_bins=n_bins).astype(np.float64)
    off_mask = 1.0 - np.eye(N, dtype=np.float64)

    abs_r_sp_clr = _clr_matrix(np.abs(base[:, :, 1]))
    abs_pcor_sp_clr = _clr_matrix(np.abs(base[:, :, 3]))

    Y_clean = np.where(np.isfinite(Y_arr), Y_arr, 0.0)
    is_count = bool(
        Y_clean.size > 0 and np.min(Y_clean) >= 0.0 and np.max(Y_clean) > 50.0
    )
    if is_count:
        Y_log = np.log1p(np.clip(Y_clean, 0.0, 1e12))
    else:
        Y_log = np.sign(Y_clean) * np.log1p(np.clip(np.abs(Y_clean), 0.0, 1e12))

    g_mean = np.mean(Y_log, axis=1, keepdims=True)
    g_centered = Y_log - g_mean
    g_var = np.mean(g_centered * g_centered, axis=1)
    valid = g_var > 1e-12
    g_std = np.sqrt(np.where(valid, g_var, 1.0))[:, None]
    Z = np.where(valid[:, None], g_centered / g_std, 0.0)

    pert_ridge = np.zeros((N, N), dtype=np.float64)
    pert_zscore = np.zeros((N, N), dtype=np.float64)
    if P is not None:
        P_arr = np.asarray(P, dtype=np.float64)
        if P_arr.shape != (N, M):
            raise ValueError(f"P shape {P_arr.shape} != Y shape {(N, M)}")
        P_clean = np.where(np.isfinite(P_arr), P_arr, 0.0)
        if np.any(np.abs(P_clean) > 1e-8):
            p_rms = np.sqrt(np.mean(P_clean * P_clean, axis=1, keepdims=True))
            p_active = p_rms[:, 0] > 1e-8
            P_std = np.where(
                p_active[:, None],
                P_clean / np.where(p_active[:, None], p_rms, 1.0),
                0.0,
            )
            gram = (P_std @ P_std.T) / float(M)
            lam = 0.25
            try:
                rhs = (P_std @ Z.T) / float(M)
                sol = np.linalg.solve(gram + lam * np.eye(N, dtype=np.float64), rhs)
                pert_ridge = np.clip(sol.T, -5.0, 5.0) * off_mask
            except np.linalg.LinAlgError:
                pert_ridge = np.zeros((N, N), dtype=np.float64)

            abs_p = np.abs(P_clean)
            active_mask = abs_p > 1e-8
            sign_p = np.sign(P_clean) * active_mask
            n_act = np.sum(active_mask, axis=1)
            n_inact = float(M) - n_act
            has_both = (n_act > 0) & (n_inact > 0)
            if np.any(has_both):
                sum_act = Z @ sign_p.T
                inact_mask = (~active_mask).astype(np.float64)
                sum_inact = Z @ inact_mask.T
                mean_sign_j = np.sum(sign_p, axis=1) / np.maximum(n_act, 1.0)
                diff = (sum_act / np.maximum(n_act[None, :], 1.0)) - (
                    sum_inact / np.maximum(n_inact[None, :], 1.0)
                ) * mean_sign_j[None, :]
                diff = np.where(has_both[None, :], diff, 0.0)
                pert_zscore = np.clip(diff, -5.0, 5.0) * off_mask

    log_n = np.full((N, N), np.log(max(N, 1)) / 5.0, dtype=np.float64) * off_mask
    log_m = np.full((N, N), np.log(max(M, 1)) / 6.0, dtype=np.float64) * off_mask
    dropout_rate = (
        np.full((N, N), float(np.mean(Y_clean == 0.0)), dtype=np.float64) * off_mask
    )
    is_count_mat = (
        np.full((N, N), 1.0 if is_count else 0.0, dtype=np.float64) * off_mask
    )

    extra = np.stack(
        [
            abs_r_sp_clr,
            abs_pcor_sp_clr,
            pert_ridge,
            pert_zscore,
            log_n,
            log_m,
            dropout_rate,
            is_count_mat,
        ],
        axis=-1,
    )
    out = np.concatenate([base, extra], axis=-1)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    out[np.arange(N), np.arange(N), :] = 0.0
    return np.asarray(out, dtype=np.float32)
