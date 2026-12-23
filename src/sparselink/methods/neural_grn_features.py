"""Permutation-equivariant GRN features for the MLX neural refiner.

All builders are pure NumPy/SciPy so training, inference, and Linux unit
tests share one implementation. Observations follow the sparselink
convention ``X`` with shape ``(M, N)`` (experiments/samples × genes) and
optional perturbations ``y`` with the same shape.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.stats import rankdata
from scipy.stats import skew as scipy_skew

# Ridge / LSCO scales, expressed relative to the mean Gram diagonal.
OBS_RIDGE_SCALES: tuple[float, ...] = (0.01, 0.1, 1.0)
LSCO_RIDGE_SCALES: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0)

NODE_FEATURE_DIM = 8
# corr, |corr|, spearman, partial corr, precision,
# 3 observational ridge, 4 LSCO signed, 4 LSCO abs,
# perturb corr, perturb response, 4 node_i, 4 node_j
PAIR_FEATURE_DIM = 5 + 3 + 4 + 4 + 2 + 8

__all__ = [
    "NODE_FEATURE_DIM",
    "PAIR_FEATURE_DIM",
    "OBS_RIDGE_SCALES",
    "LSCO_RIDGE_SCALES",
    "GRNFeatures",
    "build_grn_features",
]


@dataclass(frozen=True)
class GRNFeatures:
    """Node and pairwise tensors for one network."""

    pair: npt.NDArray[np.float64]
    node: npt.NDArray[np.float64]


def _finite(arr: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    out = np.nan_to_num(
        np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0
    )
    return np.asarray(out, dtype=np.float64)


def _maybe_log_counts(X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Log-transform non-negative count-like matrices with a wide dynamic range."""
    if X.size == 0:
        return X
    xmin = float(np.min(X))
    xmax = float(np.max(X))
    if xmin >= 0.0 and xmax > 50.0:
        return np.log1p(X)
    return X


def _robust_scale_genes(X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    median = np.median(X, axis=0)
    q75 = np.percentile(X, 75, axis=0)
    q25 = np.percentile(X, 25, axis=0)
    iqr = np.maximum(q75 - q25, 1e-8)
    return _finite((X - median) / iqr)


def _pearson(Z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    n_obs = Z.shape[0]
    centered = Z - Z.mean(axis=0, keepdims=True)
    std = centered.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    normed = centered / std
    corr = (normed.T @ normed) / max(n_obs - 1, 1)
    corr = np.clip(_finite(corr), -1.0, 1.0)
    np.fill_diagonal(corr, 0.0)
    return corr


def _spearman(X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    ranks = np.apply_along_axis(rankdata, 0, X).astype(np.float64)
    return _pearson(ranks)


def _partial_and_precision(
    Z: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    n = Z.shape[1]
    cov = np.cov(Z, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)
    cov = _finite(cov) + 1e-3 * np.eye(n)
    try:
        precision = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        precision = np.linalg.pinv(cov)
    precision = _finite(precision)
    diag = np.sqrt(np.clip(np.diag(precision), 1e-12, None))
    partial = -precision / np.outer(diag, diag)
    partial = _finite(partial)
    np.fill_diagonal(partial, 0.0)
    np.fill_diagonal(precision, 0.0)
    return partial, precision


def _obs_ridge(Z: npt.NDArray[np.float64], lam: float) -> npt.NDArray[np.float64]:
    """Leave-one-gene-out ridge: row i holds regulators of gene i."""
    n = Z.shape[1]
    gram = Z.T @ Z
    adj = np.zeros((n, n), dtype=np.float64)
    for target in range(n):
        mask = np.ones(n, dtype=bool)
        mask[target] = False
        block = gram[np.ix_(mask, mask)] + lam * np.eye(n - 1)
        rhs = gram[mask, target]
        try:
            coef = np.linalg.solve(block, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(block, rhs, rcond=None)[0]
        adj[target, mask] = coef
    return _finite(adj)


def _lsco_ridge(
    Y: npt.NDArray[np.float64],
    P: npt.NDArray[np.float64],
    lam: float,
) -> npt.NDArray[np.float64]:
    """Ridge LSCO ``Â_λ = -P Yᵀ (Y Yᵀ + λ I)⁻¹`` with ``Y, P`` as genes × experiments."""
    n = Y.shape[0]
    gram = Y @ Y.T + lam * np.eye(n)
    try:
        inv = np.linalg.inv(gram)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(gram)
    adj = -P @ Y.T @ inv
    adj = _finite(adj)
    np.fill_diagonal(adj, 0.0)
    return adj


def _perturb_stats(
    X: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Pair (i, j): association of gene i with perturbations of gene j."""
    n = X.shape[1]
    x_std = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
    y_std = np.where(y.std(axis=0) < 1e-8, 1.0, y.std(axis=0))
    x_c = (X - X.mean(axis=0, keepdims=True)) / x_std
    y_c = (y - y.mean(axis=0, keepdims=True)) / y_std
    corr = (x_c.T @ y_c) / max(X.shape[0], 1)
    response = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        peak = max(float(np.max(np.abs(y[:, j]))), 1e-8)
        perturbed = np.abs(y[:, j]) > 0.5 * peak
        if np.any(perturbed) and np.any(~perturbed):
            delta = X[perturbed].mean(axis=0) - X[~perturbed].mean(axis=0)
        elif np.any(perturbed):
            delta = X[perturbed].mean(axis=0) - X.mean(axis=0)
        else:
            delta = np.zeros(n, dtype=np.float64)
        response[:, j] = delta
    np.fill_diagonal(corr, 0.0)
    np.fill_diagonal(response, 0.0)
    return _finite(corr), _finite(response)


def _node_features(
    X_raw: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64] | None,
) -> npt.NDArray[np.float64]:
    n = X_raw.shape[1]
    node = np.zeros((n, NODE_FEATURE_DIM), dtype=np.float64)
    zero_frac = np.mean(np.abs(X_raw) < 1e-12, axis=0)
    mean = X_raw.mean(axis=0)
    var = X_raw.var(axis=0)
    with np.errstate(invalid="ignore"):
        skew = np.asarray(
            scipy_skew(X_raw, axis=0, bias=False, nan_policy="omit"), dtype=np.float64
        )
    q75 = np.percentile(X_raw, 75, axis=0)
    q25 = np.percentile(X_raw, 25, axis=0)
    iqr = q75 - q25
    mad = np.median(np.abs(X_raw - np.median(X_raw, axis=0)), axis=0)
    if y is None:
        pert_frac = np.zeros(n, dtype=np.float64)
    else:
        peak = np.max(np.abs(y), axis=0)
        thresh = 0.5 * np.maximum(peak, 1e-8)
        pert_frac = np.mean(np.abs(y) > thresh, axis=0)
    node[:, 0] = zero_frac
    node[:, 1] = np.log1p(np.abs(mean))
    node[:, 2] = np.log1p(np.maximum(var, 0.0))
    node[:, 3] = skew
    node[:, 4] = np.log1p(np.maximum(iqr, 0.0))
    node[:, 5] = np.log1p(np.maximum(mad, 0.0))
    node[:, 6] = pert_frac
    node[:, 7] = np.log1p(X_raw.shape[0]) * np.ones(n)
    return _finite(node)


def _standardize_node(node: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    out = node.copy()
    for c in range(out.shape[1]):
        col = out[:, c]
        mu = float(np.mean(col))
        sd = float(np.std(col))
        if sd < 1e-8:
            out[:, c] = 0.0
        else:
            out[:, c] = (col - mu) / sd
    return _finite(out)


def _standardize_pair(pair: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    n = pair.shape[0]
    mask = ~np.eye(n, dtype=bool)
    out = pair.copy()
    for c in range(out.shape[2]):
        vals = out[:, :, c][mask]
        mu = float(np.mean(vals)) if vals.size else 0.0
        sd = float(np.std(vals)) if vals.size else 1.0
        if sd < 1e-8:
            out[:, :, c] = 0.0
        else:
            out[:, :, c] = (out[:, :, c] - mu) / sd
        np.fill_diagonal(out[:, :, c], 0.0)
    return _finite(out)


def build_grn_features(
    X: npt.NDArray[np.floating],
    y: npt.NDArray[np.floating] | None = None,
) -> GRNFeatures:
    """Build permutation-equivariant node and pairwise GRN features.

    Args:
        X: Observations with shape ``(M, N)``.
        y: Optional perturbations with shape ``(M, N)``.

    Returns:
        ``GRNFeatures`` with ``pair`` of shape ``(N, N, C_pair)`` and
        ``node`` of shape ``(N, C_node)``.
    """
    X_arr = _finite(np.asarray(X, dtype=np.float64))
    if X_arr.ndim != 2:
        raise ValueError("X must be a 2-D array of shape (n_samples, n_genes)")
    n_obs, n_genes = X_arr.shape
    if n_genes < 2:
        raise ValueError("need at least 2 genes")
    if n_obs < 2:
        raise ValueError("need at least 2 observations")

    y_arr: npt.NDArray[np.float64] | None
    if y is None:
        y_arr = None
    else:
        y_arr = _finite(np.asarray(y, dtype=np.float64))
        if y_arr.shape != X_arr.shape:
            raise ValueError("y must have the same shape as X")

    X_work = _maybe_log_counts(X_arr)
    Z = _robust_scale_genes(X_work)
    node = _standardize_node(_node_features(X_work, y_arr))

    corr = _pearson(Z)
    spearman = _spearman(X_work)
    partial, precision = _partial_and_precision(Z)

    gram_scale = float(np.mean(np.diag(Z.T @ Z))) + 1e-8
    obs_maps = [_obs_ridge(Z, gram_scale * s) for s in OBS_RIDGE_SCALES]

    if y_arr is None:
        lsco_maps = [
            np.zeros((n_genes, n_genes), dtype=np.float64) for _ in LSCO_RIDGE_SCALES
        ]
        pert_corr = np.zeros((n_genes, n_genes), dtype=np.float64)
        pert_resp = np.zeros((n_genes, n_genes), dtype=np.float64)
    else:
        Y = X_work.T
        P = y_arr.T
        y_scale = float(np.mean(np.diag(Y @ Y.T))) + 1e-8
        lsco_maps = [_lsco_ridge(Y, P, y_scale * s) for s in LSCO_RIDGE_SCALES]
        pert_corr, pert_resp = _perturb_stats(X_work, y_arr)

    channels: list[npt.NDArray[np.float64]] = [
        corr,
        np.abs(corr),
        spearman,
        partial,
        precision,
        *obs_maps,
        *lsco_maps,
        *[np.abs(m) for m in lsco_maps],
        pert_corr,
        pert_resp,
    ]
    # Broadcast a subset of node stats into pairwise channels (src/tgt).
    for idx in (0, 2, 3, 6):
        channels.append(np.repeat(node[:, idx][:, None], n_genes, axis=1))
        channels.append(np.repeat(node[:, idx][None, :], n_genes, axis=0))

    pair = np.stack(channels, axis=-1)
    if pair.shape[-1] != PAIR_FEATURE_DIM:
        raise RuntimeError(
            f"internal feature dim mismatch: got {pair.shape[-1]}, expected {PAIR_FEATURE_DIM}"
        )
    pair = _standardize_pair(pair)
    return GRNFeatures(pair=pair, node=node)
