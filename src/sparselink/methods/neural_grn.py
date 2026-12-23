"""MLX permutation-equivariant neural GRN refiner (optional ``sparselink[mlx]``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from sparselink.base import InferenceMethod
from sparselink.methods.neural_grn_features import (
    NODE_FEATURE_DIM,
    PAIR_FEATURE_DIM,
    build_grn_features,
)
from sparselink.registry import registry
from sparselink.types import InferenceResult, InputData

mx: Any
nn: Any
try:
    import mlx.core as mx
    import mlx.nn as nn

    HAS_MLX = True
except ImportError:
    mx = None
    nn = None
    HAS_MLX = False

_MLX_IMPORT_ERROR = "neural_grn requires MLX. Install with: pip install sparselink[mlx]"

DEFAULT_D_MODEL = 48
DEFAULT_N_LAYERS = 3
DEFAULT_N_HEADS = 4

__all__ = [
    "HAS_MLX",
    "NeuralGRNMethod",
    "NeuralGRNModel",
    "default_model_config",
    "load_neural_grn_checkpoint",
    "save_neural_grn_checkpoint",
]


def default_model_config(
    d_model: int = DEFAULT_D_MODEL,
    n_layers: int = DEFAULT_N_LAYERS,
    n_heads: int = DEFAULT_N_HEADS,
) -> dict[str, Any]:
    """Return the default lightweight architecture config."""
    return {
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "c_pair": PAIR_FEATURE_DIM,
        "c_node": NODE_FEATURE_DIM,
    }


def _require_mlx() -> None:
    if not HAS_MLX:
        raise ImportError(_MLX_IMPORT_ERROR)


if HAS_MLX:

    class _SwiGLU(nn.Module):  # type: ignore[misc]
        def __init__(self, d_model: int, hidden: int) -> None:
            super().__init__()
            self.up = nn.Linear(d_model, hidden * 2)
            self.down = nn.Linear(hidden, d_model)

        def __call__(self, x: Any) -> Any:
            uv = self.up(x)
            u, v = mx.split(uv, 2, axis=-1)
            return self.down(nn.silu(u) * v)

    class _AxialBlock(nn.Module):  # type: ignore[misc]
        """Row attention, column attention, then pairwise SwiGLU."""

        def __init__(self, d_model: int, n_heads: int) -> None:
            super().__init__()
            self.row_attn = nn.MultiHeadAttention(d_model, n_heads)
            self.col_attn = nn.MultiHeadAttention(d_model, n_heads)
            self.mlp = _SwiGLU(d_model, d_model * 2)
            self.ln_row = nn.LayerNorm(d_model)
            self.ln_col = nn.LayerNorm(d_model)
            self.ln_mlp = nn.LayerNorm(d_model)

        def __call__(self, h: Any) -> Any:
            # h: (N, N, d) — rows are targets, columns are regulators.
            row = self.row_attn(h, h, h)
            h = self.ln_row(h + row)
            ht = mx.swapaxes(h, 0, 1)
            col = self.col_attn(ht, ht, ht)
            h = self.ln_col(h + mx.swapaxes(col, 0, 1))
            h = self.ln_mlp(h + self.mlp(h))
            return h

    class NeuralGRNModel(nn.Module):  # type: ignore[misc]
        """Axial-attention refiner mapping pairwise features to edges and weights."""

        def __init__(
            self,
            c_pair: int = PAIR_FEATURE_DIM,
            c_node: int = NODE_FEATURE_DIM,
            d_model: int = DEFAULT_D_MODEL,
            n_layers: int = DEFAULT_N_LAYERS,
            n_heads: int = DEFAULT_N_HEADS,
        ) -> None:
            super().__init__()
            if d_model % n_heads != 0:
                raise ValueError("d_model must be divisible by n_heads")
            self.c_pair = c_pair
            self.c_node = c_node
            self.d_model = d_model
            self.n_layers = n_layers
            self.n_heads = n_heads
            self.pair_proj = nn.Linear(c_pair, d_model)
            self.node_proj = nn.Linear(c_node, d_model)
            self.blocks = [_AxialBlock(d_model, n_heads) for _ in range(n_layers)]
            self.edge_head = nn.Linear(d_model, 1)
            self.weight_head = nn.Linear(d_model, 1)

        def __call__(self, pair: Any, node: Any) -> tuple[Any, Any]:
            h = self.pair_proj(pair)
            node_h = self.node_proj(node)
            h = h + node_h[:, None, :] + node_h[None, :, :]
            for block in self.blocks:
                h = block(h)
            edge_logits = self.edge_head(h).squeeze(-1)
            weights = self.weight_head(h).squeeze(-1)
            n = edge_logits.shape[0]
            eye = mx.eye(n)
            edge_logits = edge_logits * (1.0 - eye)
            weights = weights * (1.0 - eye)
            return edge_logits, weights

else:

    class NeuralGRNModel:  # type: ignore[no-redef]
        """Placeholder that raises if MLX is unavailable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(_MLX_IMPORT_ERROR)


def _checkpoint_dir(path: str | Path) -> Path:
    p = Path(path)
    if p.is_file():
        return p.parent
    return p


def save_neural_grn_checkpoint(
    model: Any,
    directory: str | Path,
    config: dict[str, Any],
    metrics: dict[str, Any] | None = None,
) -> Path:
    """Write ``weights.safetensors``, ``config.json``, and optional metrics."""
    _require_mlx()
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    model.save_weights(str(out / "weights.safetensors"))
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if metrics is not None:
        log_path = out / "metrics.jsonl"
        with log_path.open("a") as handle:
            handle.write(json.dumps(metrics) + "\n")
    return out


def load_neural_grn_checkpoint(
    path: str | Path,
) -> tuple[Any, dict[str, Any]]:
    """Load a NeuralGRNModel and config from a checkpoint directory or file."""
    _require_mlx()
    directory = _checkpoint_dir(path)
    config_path = directory / "config.json"
    weights_path = directory / "weights.safetensors"
    if path and Path(path).is_file() and Path(path).suffix == ".safetensors":
        weights_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"missing checkpoint config: {config_path}")
    if not weights_path.exists():
        raise FileNotFoundError(f"missing checkpoint weights: {weights_path}")
    config = json.loads(config_path.read_text())
    model = NeuralGRNModel(
        c_pair=int(config.get("c_pair", PAIR_FEATURE_DIM)),
        c_node=int(config.get("c_node", NODE_FEATURE_DIM)),
        d_model=int(config.get("d_model", DEFAULT_D_MODEL)),
        n_layers=int(config.get("n_layers", DEFAULT_N_LAYERS)),
        n_heads=int(config.get("n_heads", DEFAULT_N_HEADS)),
    )
    model.load_weights(str(weights_path))
    model.eval()
    return model, config


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x_arr, -60.0, 60.0)))


@registry.register
class NeuralGRNMethod(InferenceMethod):
    """Neural GRN inference via an MLX axial-attention refiner.

    Requires a trained checkpoint and ``pip install sparselink[mlx]``.
    """

    name = "neural_grn"

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(checkpoint=checkpoint, **kwargs)
        self.checkpoint = checkpoint
        self._model: Any | None = None
        self._config: dict[str, Any] | None = None

    def _ensure_model(self) -> Any:
        _require_mlx()
        if self.checkpoint is None:
            raise ValueError(
                "neural_grn requires a trained checkpoint. "
                "Train with `train-grn` and pass checkpoint=..."
            )
        if self._model is None:
            self._model, self._config = load_neural_grn_checkpoint(self.checkpoint)
        return self._model

    def fit(self, X: InputData, y: InputData | None = None) -> InferenceResult:
        """Run the neural refiner and return a signed score matrix.

        Args:
            X: Observations (samples x genes).
            y: Optional perturbation matrix (samples x genes).
        """
        model = self._ensure_model()
        X_arr = np.asarray(self._to_array(X), dtype=np.float64)
        y_arr = None if y is None else np.asarray(self._to_array(y), dtype=np.float64)
        feats = build_grn_features(X_arr, y_arr)
        pair = mx.array(feats.pair.astype(np.float32))
        node = mx.array(feats.node.astype(np.float32))
        logits, weights = model(pair, node)
        mx.eval(logits, weights)
        logits_np = np.array(logits, dtype=np.float64)
        weights_np = np.array(weights, dtype=np.float64)
        probs = _sigmoid(logits_np)
        scores = probs * weights_np
        np.fill_diagonal(scores, 0.0)
        np.fill_diagonal(probs, 0.0)
        np.fill_diagonal(weights_np, 0.0)
        return InferenceResult(
            adjacency_matrix=scores,
            metadata={
                "edge_logits": logits_np,
                "edge_probs": probs,
                "weights": weights_np,
                "checkpoint": str(self.checkpoint),
            },
        )
