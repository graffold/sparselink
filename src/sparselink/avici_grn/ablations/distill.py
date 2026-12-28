"""Classical-method ranking distillation helpers.

Training and teacher generation use only synthetic simulators. This module never
reads BEELINE, BoolODE, GeneNetWeaver, DREAM4, or held-out GeneSPIDER data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

mx: Any
try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    mx = None
    HAS_MLX = False

_MLX_IMPORT_ERROR = (
    "MLX distillation loss requires MLX. Install with: pip install sparselink[mlx]"
)

__all__ = [
    "HAS_MLX",
    "ranking_distill_loss",
    "ranking_distill_loss_numpy",
    "teacher_rank_from_scores",
]


def teacher_rank_from_scores(
    scores: npt.NDArray[np.floating],
) -> npt.NDArray[np.float32]:
    """Convert an (N, N) teacher score matrix to off-diagonal ranks in [0, 1]."""
    s = np.asarray(scores, dtype=np.float64).copy()
    np.fill_diagonal(s, 0.0)
    n = s.shape[0]
    mask = ~np.eye(n, dtype=bool)
    vals = np.abs(s[mask])
    if vals.size == 0:
        return np.zeros_like(s, dtype=np.float32)
    order = np.argsort(np.argsort(vals)).astype(np.float64)
    ranks = np.zeros_like(s, dtype=np.float64)
    ranks[mask] = order / max(float(vals.size - 1), 1.0)
    return ranks.astype(np.float32)


def ranking_distill_loss_numpy(
    edge_logits: npt.NDArray[np.floating],
    teacher_rank: npt.NDArray[np.floating],
    tau: float = 0.5,
) -> float:
    """CPU reference of the scale-invariant ranking distillation loss."""
    s = np.asarray(edge_logits, dtype=np.float64)
    t = np.asarray(teacher_rank, dtype=np.float64)
    n = s.shape[0]
    mask = 1.0 - np.eye(n, dtype=np.float64)
    n_off = max(float(np.sum(mask)), 1.0)
    s = np.clip(s, -30.0, 30.0) * mask
    t = t * mask
    s_mean = float(np.sum(s) / n_off)
    t_mean = float(np.sum(t) / n_off)
    s_c = (s - s_mean) * mask
    t_c = (t - t_mean) * mask
    s_std = float(np.sqrt(np.sum(s_c * s_c) / n_off + 1e-6))
    t_std = float(np.sqrt(np.sum(t_c * t_c) / n_off + 1e-6))
    s_z = (s_c / s_std) * mask
    t_z = (t_c / t_std) * mask
    corr = float(np.sum(s_z * t_z) / n_off)
    loss_corr = 1.0 - float(np.clip(corr, -1.0, 1.0))
    s_scaled = np.where(mask > 0.5, s_z / tau, -1e9).reshape(-1)
    t_scaled = np.where(mask > 0.5, t_z / tau, -1e9).reshape(-1)
    log_q = t_scaled - float(
        np.log(np.sum(np.exp(t_scaled - np.max(t_scaled)))) + np.max(t_scaled)
    )
    log_p = s_scaled - float(
        np.log(np.sum(np.exp(s_scaled - np.max(s_scaled)))) + np.max(s_scaled)
    )
    q = np.exp(log_q)
    kl = float(np.sum(np.where(mask.reshape(-1) > 0.5, q * (log_q - log_p), 0.0)))
    return 0.5 * loss_corr + 0.5 * kl


def ranking_distill_loss(
    edge_logits: Any,
    teacher_rank: Any,
    tau: float = 0.5,
) -> Any:
    """MLX scale-invariant off-diagonal ranking distillation loss."""
    if not HAS_MLX:
        raise ImportError(_MLX_IMPORT_ERROR)
    N = edge_logits.shape[0]
    mask = 1.0 - mx.eye(N, dtype=mx.float32)
    n_off = mx.maximum(mx.sum(mask), 1.0)
    s = mx.clip(edge_logits, -30.0, 30.0) * mask
    t = teacher_rank * mask
    s_mean = mx.sum(s) / n_off
    t_mean = mx.sum(t) / n_off
    s_c = (s - s_mean) * mask
    t_c = (t - t_mean) * mask
    s_std = mx.sqrt(mx.sum(s_c * s_c) / n_off + 1e-6)
    t_std = mx.sqrt(mx.sum(t_c * t_c) / n_off + 1e-6)
    s_z = (s_c / s_std) * mask
    t_z = (t_c / t_std) * mask
    corr = mx.sum(s_z * t_z) / n_off
    loss_corr = 1.0 - mx.clip(corr, -1.0, 1.0)
    neg_inf = mx.array(-1e9, dtype=mx.float32)
    s_scaled = mx.where(mask > 0.5, s_z / tau, neg_inf).reshape((-1,))
    t_scaled = mx.where(mask > 0.5, t_z / tau, neg_inf).reshape((-1,))
    log_q = t_scaled - mx.logsumexp(t_scaled)
    log_p = s_scaled - mx.logsumexp(s_scaled)
    q = mx.exp(log_q)
    kl = mx.sum(mx.where(mask.reshape((-1,)) > 0.5, q * (log_q - log_p), 0.0))
    return 0.5 * loss_corr + 0.5 * kl
