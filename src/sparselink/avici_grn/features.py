"""Raw (genes x samples) token feature builder for AVICI-style GRN transformer."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FEATURE_DIM = 11

__all__ = ["FEATURE_DIM", "build_raw_matrix_features"]


def build_raw_matrix_features(
    Y: npt.NDArray[np.floating],
    P: npt.NDArray[np.floating] | None = None,
) -> npt.NDArray[np.float32]:
    """Build (N, M, FEATURE_DIM) float32 tensor from expression Y (N, M) and perturbation P (N, M).

    Channels:
      0: per-gene z-scored Y_log (across samples M)
      1: per-sample z-scored Y_log (across genes N)
      2: raw signed log1p(|Y|) / 5.0
      3: exact zero/dropout indicator I(Y == 0)
      4: count-regime indicator I(min(Y) >= 0 and max(Y) > 50)
      5: perturbation value P[i, j] (clamped to [-10, 10])
      6: perturbation magnitude |P[i, j]| (clamped to [0, 10])
      7: perturbed indicator I(|P[i, j]| > 1e-8)
      8: has_P indicator (1.0 if P is provided and has nonzero entries, else 0.0)
      9: log(N) / 5.0
     10: log(M) / 6.0
    """
    Y_arr = np.asarray(Y, dtype=np.float64)
    if Y_arr.ndim != 2:
        raise ValueError(f"Y must be 2D (N, M), got shape {Y_arr.shape}")
    N, M = Y_arr.shape
    Y_clean = np.where(np.isfinite(Y_arr), Y_arr, 0.0)

    if P is None:
        P_clean = np.zeros((N, M), dtype=np.float64)
        has_p_val = 0.0
    else:
        P_arr = np.asarray(P, dtype=np.float64)
        if P_arr.shape != (N, M):
            raise ValueError(f"P shape {P_arr.shape} does not match Y shape {(N, M)}")
        P_clean = np.where(np.isfinite(P_arr), P_arr, 0.0)
        has_p_val = 1.0 if np.any(np.abs(P_clean) > 1e-8) else 0.0

    is_count = bool(
        Y_clean.size > 0 and np.min(Y_clean) >= 0.0 and np.max(Y_clean) > 50.0
    )
    if is_count:
        Y_log = np.log1p(np.clip(Y_clean, 0.0, 1e12))
    else:
        Y_log = np.sign(Y_clean) * np.log1p(np.clip(np.abs(Y_clean), 0.0, 1e12))

    # Channel 0: per-gene z-score across samples M
    g_mean = np.mean(Y_log, axis=1, keepdims=True)
    g_std = np.sqrt(np.var(Y_log, axis=1, keepdims=True) + 1e-6)
    ch0 = np.clip((Y_log - g_mean) / g_std, -10.0, 10.0)

    # Channel 1: per-sample z-score across genes N
    s_mean = np.mean(Y_log, axis=0, keepdims=True)
    s_std = np.sqrt(np.var(Y_log, axis=0, keepdims=True) + 1e-6)
    ch1 = np.clip((Y_log - s_mean) / s_std, -10.0, 10.0)

    # Channel 2: raw signed log1p(|Y|) scaled
    ch2 = np.clip(
        np.sign(Y_clean) * np.log1p(np.clip(np.abs(Y_clean), 0.0, 1e12)) / 5.0,
        -10.0,
        10.0,
    )

    # Channel 3: exact zero/dropout indicator
    ch3 = (Y_clean == 0.0).astype(np.float64)

    # Channel 4: count-regime indicator
    ch4 = np.full((N, M), 1.0 if is_count else 0.0, dtype=np.float64)

    # Channels 5-8: perturbation channels
    ch5 = np.clip(P_clean, -10.0, 10.0)
    ch6 = np.clip(np.abs(P_clean), 0.0, 10.0)
    ch7 = (np.abs(P_clean) > 1e-8).astype(np.float64)
    ch8 = np.full((N, M), has_p_val, dtype=np.float64)

    # Channels 9-10: size context scalars
    ch9 = np.full((N, M), np.log(max(N, 1)) / 5.0, dtype=np.float64)
    ch10 = np.full((N, M), np.log(max(M, 1)) / 6.0, dtype=np.float64)

    feats = np.stack(
        [ch0, ch1, ch2, ch3, ch4, ch5, ch6, ch7, ch8, ch9, ch10],
        axis=-1,
    )
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return np.asarray(feats, dtype=np.float32)
