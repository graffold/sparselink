"""Fast, permutation-equivariant pairwise edge priors for hybrid AVICI-GRN.

Orientation convention (matching GeneSPIDER / sparselink):
  Row i = target gene i, Column j = regulator/source gene j.
  E[i, j, :] corresponds to directed edge j -> i (A[i, j]).
  Diagonal E[i, i, :] is strictly 0.

Channels (EDGE_PRIOR_DIM = 10):
  0: r_pearson           - Pearson correlation on log-transformed Y
  1: r_spearman          - Spearman rank correlation on log-transformed Y
  2: pcor_pearson        - OAS shrinkage partial correlation on standardized Y
  3: pcor_spearman       - OAS shrinkage partial correlation on rank-standardized Y
  4: mi_raw              - Quantile-binned Mutual Information (normalized by log(B))
  5: mi_clr              - CLR background-corrected MI (z-scored across rows & cols)
  6: beta_ridge_pearson  - Asymmetric multivariate ridge slope -Prec[i,j]/Prec[i,i] (j -> i)
  7: beta_ridge_spearman - Asymmetric multivariate ridge slope on rank-standardized Y (j -> i)
  8: has_P               - 1.0 if perturbation matrix P is present & nonzero, else 0.0
  9: pert_resp           - Directed perturbation response of target i to perturbing j (j -> i)
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.stats import rankdata

EDGE_PRIOR_DIM = 10
EDGE_PRIOR_NAMES: tuple[str, ...] = (
    "r_pearson",
    "r_spearman",
    "pcor_pearson",
    "pcor_spearman",
    "mi_raw",
    "mi_clr",
    "beta_ridge_pearson",
    "beta_ridge_spearman",
    "has_P",
    "pert_resp",
)


def _oas_precision(
    S: npt.NDArray[np.float64], n_samples: int
) -> npt.NDArray[np.float64]:
    """Compute Oracle Approximating Shrinkage (OAS) regularized precision matrix.

    Strictly permutation-equivariant over genes because tr(S) and tr(S^2) are
    invariant to symmetric row/column permutations.
    """
    N = S.shape[0]
    if N <= 1:
        return np.ones((N, N), dtype=np.float64)

    tr_s = float(np.trace(S))
    tr_s2 = float(np.sum(S * S))
    denom = (float(n_samples) + 1.0 - 2.0 / N) * (tr_s2 - (tr_s * tr_s) / N)
    if denom <= 1e-12 or not np.isfinite(denom):
        rho = 0.5
    else:
        num = (1.0 - 2.0 / N) * tr_s2 + tr_s * tr_s
        rho = float(np.clip(num / denom, 0.01, 0.85))

    mu = tr_s / float(N)
    if mu <= 1e-12 or not np.isfinite(mu):
        mu = 1.0
    sigma = (1.0 - rho) * S + rho * mu * np.eye(N, dtype=np.float64)
    try:
        prec = np.linalg.inv(sigma)
    except np.linalg.LinAlgError:
        prec = np.linalg.pinv(sigma)
    return np.where(np.isfinite(prec), prec, 0.0)


def _pcor_and_beta_from_prec(
    prec: npt.NDArray[np.float64],
    valid_mask: npt.NDArray[np.bool_],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Extract partial correlation and asymmetric ridge slope from precision matrix."""
    diag = np.maximum(np.diag(prec), 1e-12)
    inv_sqrt_diag = 1.0 / np.sqrt(diag)
    pcor = -prec * np.outer(inv_sqrt_diag, inv_sqrt_diag)
    pcor = np.clip(pcor, -1.0, 1.0)

    # Directed multivariate ridge slope: target i regressed on regulator j
    # beta[i, j] = -Prec[i, j] / Prec[i, i]
    beta = -prec / diag[:, None]
    beta = np.clip(beta, -5.0, 5.0)

    pair_valid = valid_mask[:, None] & valid_mask[None, :]
    pcor = np.where(pair_valid, pcor, 0.0)
    beta = np.where(pair_valid, beta, 0.0)
    np.fill_diagonal(pcor, 0.0)
    np.fill_diagonal(beta, 0.0)
    return pcor, beta


def _quantile_mi_and_clr(
    ranks: npt.NDArray[np.float64],
    valid_mask: npt.NDArray[np.bool_],
    n_bins: int = 8,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Vectorized quantile-binned Mutual Information and CLR background-corrected MI."""
    N, M = ranks.shape
    if N <= 1 or M <= 1:
        z = np.zeros((N, N), dtype=np.float64)
        return z, z

    u = (ranks - 0.5) / float(M)
    bins = np.clip((u * n_bins).astype(np.int32), 0, n_bins - 1)
    if not np.all(valid_mask):
        bins[~valid_mask, :] = 0

    H = np.zeros((N, n_bins, M), dtype=np.float32)
    H[np.arange(N)[:, None], bins, np.arange(M)[None, :]] = 1.0
    H_flat = H.reshape(N * n_bins, M)

    # Single BLAS SGEMM for all pairwise joint histograms
    joint = (H_flat @ H_flat.T).reshape(N, n_bins, N, n_bins)
    inv_m = np.float32(1.0 / float(M))
    pxy = joint * inv_m  # (N, B, N, B)
    px = H.sum(axis=2) * inv_m  # (N, B)

    # H(X) and H(X, Y) via single log pass
    px_safe = np.maximum(px, np.float32(1e-12))
    h_x = -np.sum(
        np.where(px > 1e-12, px * np.log(px_safe), np.float32(0.0)), axis=1
    ).astype(np.float64)

    pxy_safe = np.maximum(pxy, np.float32(1e-12))
    h_xy = -np.sum(
        np.where(pxy > 1e-12, pxy * np.log(pxy_safe), np.float32(0.0)),
        axis=(1, 3),
    ).astype(np.float64)

    mi_raw = np.maximum(0.0, h_x[:, None] + h_x[None, :] - h_xy) / np.log(float(n_bins))
    pair_valid = valid_mask[:, None] & valid_mask[None, :]
    mi_raw = np.where(pair_valid, np.clip(mi_raw, 0.0, 2.0), 0.0)
    np.fill_diagonal(mi_raw, 0.0)

    # CLR: z-score off-diagonal MI across rows and cols
    if N <= 2:
        mi_clr = np.zeros((N, N), dtype=np.float64)
    else:
        off_count = float(N - 1)
        row_sum = np.sum(mi_raw, axis=1)
        row_mean = row_sum / off_count
        diff = mi_raw - row_mean[:, None]
        np.fill_diagonal(diff, 0.0)
        row_var = np.sum(diff * diff, axis=1) / off_count
        row_std = np.sqrt(np.maximum(row_var, 0.0)) + 1e-6

        z_row = np.maximum(0.0, (mi_raw - row_mean[:, None]) / row_std[:, None])
        z_col = np.maximum(0.0, (mi_raw - row_mean[None, :]) / row_std[None, :])
        mi_clr = np.sqrt(0.5 * (z_row * z_row + z_col * z_col))
        mi_clr = np.where(pair_valid, np.clip(mi_clr / 3.0, 0.0, 5.0), 0.0)
        np.fill_diagonal(mi_clr, 0.0)

    return mi_raw, mi_clr


def compute_edge_priors(
    Y: npt.NDArray[np.floating],
    P: npt.NDArray[np.floating] | None = None,
    n_bins: int = 8,
) -> npt.NDArray[np.float32]:
    """Compute (N, N, EDGE_PRIOR_DIM) float32 pairwise edge prior tensor.

    Strictly permutation-equivariant over genes, NaN-safe, zero diagonal.
    """
    Y_arr = np.asarray(Y, dtype=np.float64)
    if Y_arr.ndim != 2:
        raise ValueError(f"Expected 2D Y of shape (N, M), got {Y_arr.shape}")
    N, M = Y_arr.shape
    Y_clean = np.where(np.isfinite(Y_arr), Y_arr, 0.0)

    if M == 0 or N == 0:
        return np.zeros((N, N, EDGE_PRIOR_DIM), dtype=np.float32)

    is_count = bool(
        Y_clean.size > 0 and np.min(Y_clean) >= 0.0 and np.max(Y_clean) > 50.0
    )
    if is_count:
        Y_log = np.log1p(np.clip(Y_clean, 0.0, 1e12))
    else:
        Y_log = np.sign(Y_clean) * np.log1p(np.clip(np.abs(Y_clean), 0.0, 1e12))

    # Standardize Y_log per gene
    g_mean = np.mean(Y_log, axis=1, keepdims=True)
    g_centered = Y_log - g_mean
    g_var = np.mean(g_centered * g_centered, axis=1)
    valid_mask = g_var > 1e-12
    g_std = np.sqrt(np.where(valid_mask, g_var, 1.0))[:, None]
    Z = np.where(valid_mask[:, None], g_centered / g_std, 0.0)

    # Pearson correlation + OAS shrinkage partial correlation + asymmetric ridge slope
    S_pearson = (Z @ Z.T) / float(M)
    r_pearson = np.clip(S_pearson, -1.0, 1.0)
    pair_valid = valid_mask[:, None] & valid_mask[None, :]
    r_pearson = np.where(pair_valid, r_pearson, 0.0)
    np.fill_diagonal(r_pearson, 0.0)

    S_p_reg = r_pearson.copy()
    np.fill_diagonal(S_p_reg, 1.0)
    prec_p = _oas_precision(S_p_reg, M)
    pcor_pearson, beta_pearson = _pcor_and_beta_from_prec(prec_p, valid_mask)

    # Rank transform per gene (average ranks for ties) -> Spearman + rank pcor + MI/CLR
    ranks = rankdata(Y_log, axis=1).astype(np.float64)
    r_centered = ranks - np.mean(ranks, axis=1, keepdims=True)
    r_var = np.mean(r_centered * r_centered, axis=1)
    r_valid = valid_mask & (r_var > 1e-12)
    r_std = np.sqrt(np.where(r_valid, r_var, 1.0))[:, None]
    Z_rank = np.where(r_valid[:, None], r_centered / r_std, 0.0)

    S_spearman = (Z_rank @ Z_rank.T) / float(M)
    r_spearman = np.clip(S_spearman, -1.0, 1.0)
    r_pair_valid = r_valid[:, None] & r_valid[None, :]
    r_spearman = np.where(r_pair_valid, r_spearman, 0.0)
    np.fill_diagonal(r_spearman, 0.0)

    S_r_reg = r_spearman.copy()
    np.fill_diagonal(S_r_reg, 1.0)
    prec_r = _oas_precision(S_r_reg, M)
    pcor_spearman, beta_spearman = _pcor_and_beta_from_prec(prec_r, r_valid)

    mi_raw, mi_clr = _quantile_mi_and_clr(ranks, r_valid, n_bins=n_bins)

    # Perturbation channels (has_P and directed response of target i to perturbing j)
    off_mask = 1.0 - np.eye(N, dtype=np.float64)
    if P is None:
        has_p_mat = np.zeros((N, N), dtype=np.float64)
        pert_resp = np.zeros((N, N), dtype=np.float64)
    else:
        P_arr = np.asarray(P, dtype=np.float64)
        if P_arr.shape != (N, M):
            raise ValueError(f"P shape {P_arr.shape} does not match Y shape {(N, M)}")
        P_clean = np.where(np.isfinite(P_arr), P_arr, 0.0)
        has_p = bool(np.any(np.abs(P_clean) > 1e-8))
        has_p_mat = np.full((N, N), 1.0 if has_p else 0.0, dtype=np.float64) * off_mask
        if has_p:
            p_norm = np.sqrt(np.sum(P_clean * P_clean, axis=1))
            p_active = p_norm > 1e-8
            P_unit = np.where(
                p_active[:, None],
                P_clean / np.where(p_active, p_norm, 1.0)[:, None],
                0.0,
            )
            # (Z @ P_unit.T)[i, j]: correlation-like response of target i to perturbing regulator j
            pert_resp = (Z @ P_unit.T) / np.sqrt(float(M))
            pert_resp = np.clip(pert_resp, -5.0, 5.0) * off_mask
        else:
            pert_resp = np.zeros((N, N), dtype=np.float64)

    priors = np.stack(
        [
            r_pearson,
            r_spearman,
            pcor_pearson,
            pcor_spearman,
            mi_raw,
            mi_clr,
            beta_pearson,
            beta_spearman,
            has_p_mat,
            pert_resp,
        ],
        axis=-1,
    )
    priors = np.nan_to_num(priors, nan=0.0, posinf=0.0, neginf=0.0)
    return np.asarray(priors, dtype=np.float32)
