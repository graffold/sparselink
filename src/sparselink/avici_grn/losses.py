"""Ranking / AUPR-aligned + Calibrated Focal BCE + Signed Huber loss in MLX."""

from __future__ import annotations

from typing import Any

mx: Any
try:
    import mlx.core as mx

    HAS_MLX = True
except ImportError:
    mx = None
    HAS_MLX = False

_MLX_IMPORT_ERROR = (
    "avici_grn losses require MLX. Install with: pip install sparselink[mlx]"
)

__all__ = ["HAS_MLX", "avici_grn_loss"]


def _require_mlx() -> None:
    if not HAS_MLX:
        raise ImportError(_MLX_IMPORT_ERROR)


def _smooth_ranking_loss(
    scores: Any,
    pos_mask: Any,
    neg_mask: Any,
    tau: float,
) -> Any:
    """Exact O(N^2) smooth pairwise ranking / AUPR surrogate loss.

    Computes:
      mean_{p in pos} log(1 + (1/|neg|) * sum_{n in neg} exp((s_n - s_p) / tau))
    Using the exact identity:
      log((1/|neg|) * sum_{n in neg} exp((s_n - s_p) / tau))
        = logsumexp_{n in neg}(s_n / tau) - log(|neg|) - s_p / tau
    """
    _require_mlx()
    n_pos = mx.sum(pos_mask)
    n_neg = mx.sum(neg_mask)
    has_both = (n_pos > 0.5) & (n_neg > 0.5)

    scaled = scores / tau
    # Mask out non-negatives with a large negative constant for logsumexp
    neg_scores = mx.where(neg_mask > 0.5, scaled, -1e9)
    max_neg = mx.max(neg_scores)
    # Numerically stable logsumexp over negative edges
    exp_neg = mx.where(neg_mask > 0.5, mx.exp(neg_scores - max_neg), 0.0)
    lse_neg = (
        max_neg
        + mx.log(mx.maximum(mx.sum(exp_neg), 1e-12))
        - mx.log(mx.maximum(n_neg, 1.0))
    )

    # softplus(lse_neg - s_p / tau) for each positive edge
    diff = lse_neg - scaled
    sp = mx.maximum(diff, 0.0) + mx.log(1.0 + mx.exp(-mx.abs(diff)))
    loss = mx.sum(pos_mask * sp) / mx.maximum(n_pos, 1.0)
    return mx.where(has_both, loss, mx.array(0.0, dtype=mx.float32))


def avici_grn_loss(
    edge_logits: Any,
    signed_weights: Any,
    A_true: Any,
    focal_gamma: float = 2.0,
    huber_delta: float = 1.0,
    w_focal: float = 1.0,
    w_rank_auroc: float = 0.5,
    w_rank_aupr: float = 0.5,
    w_huber: float = 0.25,
    w_l1: float = 1e-4,
) -> tuple[Any, dict[str, Any]]:
    """Combined calibrated BCE + dual-temperature AUPR/AUROC ranking + signed Huber loss."""
    _require_mlx()
    N = A_true.shape[0]
    mask = 1.0 - mx.eye(N, dtype=mx.float32)
    n_off = mx.maximum(mx.sum(mask), 1.0)

    y_bin = (mx.abs(A_true) > 0.0).astype(mx.float32) * mask
    neg_mask = (1.0 - y_bin) * mask

    # 1. Class-balanced Focal BCE (numerically stable)
    logits = mx.clip(edge_logits, -30.0, 30.0)
    prob = mx.sigmoid(logits)
    bce = (
        mx.maximum(logits, 0.0) - logits * y_bin + mx.log(1.0 + mx.exp(-mx.abs(logits)))
    )
    pt = y_bin * prob + (1.0 - y_bin) * (1.0 - prob)
    pos_rate = mx.clip(mx.sum(y_bin) / n_off, 1e-3, 0.5)
    alpha = 1.0 - pos_rate
    alpha_t = y_bin * alpha + (1.0 - y_bin) * (1.0 - alpha)
    focal_loss = mx.sum(mask * alpha_t * ((1.0 - pt) ** focal_gamma) * bce) / n_off

    # 2. Dual-temperature smooth ranking / AUPR surrogate loss
    # tau=1.0: global AUROC-like ranking; tau=0.35: top-heavy hard-negative AUPR ranking
    rank_auroc = _smooth_ranking_loss(logits, y_bin, neg_mask, tau=1.0)
    rank_aupr = _smooth_ranking_loss(logits, y_bin, neg_mask, tau=0.35)

    # 3. Signed weight Huber loss + L1 regularization
    err = (signed_weights - A_true) * mask
    abs_err = mx.abs(err)
    quad = mx.minimum(abs_err, huber_delta)
    huber = 0.5 * (quad**2) + huber_delta * (abs_err - quad)
    edge_w = mx.where(y_bin > 0.5, 1.0, 0.1) * mask
    huber_loss = mx.sum(edge_w * huber) / mx.maximum(mx.sum(edge_w), 1.0)
    l1_loss = mx.sum(mx.abs(signed_weights) * mask) / n_off

    total = (
        w_focal * focal_loss
        + w_rank_auroc * rank_auroc
        + w_rank_aupr * rank_aupr
        + w_huber * huber_loss
        + w_l1 * l1_loss
    )
    parts = {
        "total": total,
        "focal": focal_loss,
        "rank_auroc": rank_auroc,
        "rank_aupr": rank_aupr,
        "huber": huber_loss,
    }
    return total, parts
