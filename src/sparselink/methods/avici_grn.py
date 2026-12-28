"""MLX AVICI-style raw-matrix 2D GRN transformer (optional ``sparselink[mlx]``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np

from sparselink.avici_grn.checkpoint import load_avici_grn_checkpoint
from sparselink.avici_grn.features import build_raw_matrix_features
from sparselink.avici_grn.model import HAS_MLX
from sparselink.base import InferenceMethod
from sparselink.registry import registry
from sparselink.types import InferenceResult, InputData

ScoreMode = Literal["prob_signed", "signed_score"]

_MLX_IMPORT_ERROR = "avici_grn requires MLX. Install with: pip install sparselink[mlx]"

__all__ = ["HAS_MLX", "AviciGRNMethod"]


def _require_mlx() -> Any:
    if not HAS_MLX:
        raise ImportError(_MLX_IMPORT_ERROR)
    import mlx.core as mx

    return mx


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x_arr, -60.0, 60.0)))


def score_edges(
    edge_logits: np.ndarray,
    signed_weights: np.ndarray,
    mode: ScoreMode = "prob_signed",
) -> np.ndarray:
    """Convert model heads to a signed adjacency score matrix.

    ``prob_signed`` (default): ``sigmoid(edge_logits) * sign(signed_weights)``.
    ``signed_score``: ``sigmoid(edge_logits) * signed_weights``.
    """
    probs = _sigmoid(edge_logits)
    weights = np.asarray(signed_weights, dtype=np.float64)
    if mode == "prob_signed":
        scores = probs * np.sign(weights)
    elif mode == "signed_score":
        scores = probs * weights
    else:
        raise ValueError("score must be 'prob_signed' or 'signed_score'")
    np.fill_diagonal(scores, 0.0)
    return np.asarray(scores, dtype=np.float64)


@registry.register
class AviciGRNMethod(InferenceMethod):
    """Directed GRN inference via the AVICI-style 2D alternating-attention transformer.

    Requires a trained checkpoint and ``pip install sparselink[mlx]``.
    Observations follow the sparselink convention ``X`` with shape
    ``(samples, genes)``. Optional ``y`` is the perturbation matrix with
    the same shape. Pass ``y=None`` for observational / BEELINE inputs.
    """

    name = "avici_grn"

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        score: ScoreMode = "prob_signed",
        **kwargs: Any,
    ) -> None:
        super().__init__(checkpoint=checkpoint, score=score, **kwargs)
        self.checkpoint = checkpoint
        self.score = score
        self._model: Any | None = None
        self._config: Any | None = None

    def _ensure_model(self) -> Any:
        _require_mlx()
        if self.checkpoint is None:
            raise ValueError(
                "avici_grn requires a trained checkpoint. "
                "Train with `train-avici-grn` and pass checkpoint=..."
            )
        if self._model is None:
            self._model, self._config = load_avici_grn_checkpoint(self.checkpoint)
        return self._model

    def fit(self, X: InputData, y: InputData | None = None) -> InferenceResult:
        """Run the transformer and return a signed score matrix.

        Args:
            X: Observations (samples x genes).
            y: Optional perturbation matrix (samples x genes). ``None`` is
                supported and sets the ``has_P`` feature channel to 0.
        """
        mx = _require_mlx()
        model = self._ensure_model()
        X_arr = np.asarray(self._to_array(X), dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D (samples, genes), got {X_arr.shape}")
        Y = X_arr.T
        if y is None:
            P = None
        else:
            y_arr = np.asarray(self._to_array(y), dtype=np.float64)
            if y_arr.shape != X_arr.shape:
                raise ValueError(
                    f"y shape {y_arr.shape} does not match X shape {X_arr.shape}"
                )
            P = y_arr.T
        feats = build_raw_matrix_features(Y, P)
        logits, weights = model(mx.array(feats))
        mx.eval(logits, weights)
        logits_np = np.array(logits, dtype=np.float64)
        weights_np = np.array(weights, dtype=np.float64)
        probs = _sigmoid(logits_np)
        scores = score_edges(logits_np, weights_np, mode=self.score)
        signed_score = score_edges(logits_np, weights_np, mode="signed_score")
        np.fill_diagonal(probs, 0.0)
        np.fill_diagonal(weights_np, 0.0)
        return InferenceResult(
            adjacency_matrix=scores,
            metadata={
                "edge_logits": logits_np,
                "edge_probs": probs,
                "signed_weights": weights_np,
                "prob_signed": score_edges(logits_np, weights_np, mode="prob_signed"),
                "signed_score": signed_score,
                "score": self.score,
                "checkpoint": str(self.checkpoint),
                "has_P": P is not None,
            },
        )
