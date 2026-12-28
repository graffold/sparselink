"""Per-gene inverse-normal quantile transform and symmetrization helpers."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.stats import norm, rankdata

from sparselink.avici_grn.features import build_raw_matrix_features

__all__ = ["transform_qnorm", "build_qnorm_matrix_features", "apply_sym"]


def transform_qnorm(Y: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    """Per-gene inverse-normal quantile transform."""
    Y_arr = np.asarray(Y, dtype=np.float64)
    if Y_arr.ndim != 2:
        raise ValueError(f"Y must be 2D (N, M), got shape {Y_arr.shape}")
    _N, M = Y_arr.shape
    Y_clean = np.where(np.isfinite(Y_arr), Y_arr, 0.0)
    ranks = rankdata(Y_clean, axis=1)
    u = (ranks - 0.5) / float(max(M, 1))
    q = np.asarray(norm.ppf(np.clip(u, 1e-6, 1.0 - 1e-6)), dtype=np.float64)
    var = np.var(Y_clean, axis=1)
    q[var <= 1e-12, :] = 0.0
    return q


def build_qnorm_matrix_features(
    Y: npt.NDArray[np.floating],
    P: npt.NDArray[np.floating] | None = None,
) -> npt.NDArray[np.float32]:
    """Apply per-gene inverse-normal transform, then build raw-matrix features."""
    return build_raw_matrix_features(transform_qnorm(Y), P)


def apply_sym(pred: npt.NDArray[np.floating], mode: str) -> npt.NDArray[np.float64]:
    """Apply scoring symmetrization: directed, sym_mean, or sym_max."""
    p = np.asarray(pred, dtype=np.float64).copy()
    np.fill_diagonal(p, 0.0)
    if mode == "directed":
        return p
    a = np.abs(p)
    if mode == "sym_mean":
        s = 0.5 * (a + a.T)
    elif mode == "sym_max":
        s = np.maximum(a, a.T)
    else:
        raise ValueError(f"Unknown sym mode: {mode}")
    np.fill_diagonal(s, 0.0)
    return np.asarray(s, dtype=np.float64)
