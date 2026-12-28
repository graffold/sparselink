"""Residual edge head on top of a frozen avici_grn backbone."""

from __future__ import annotations

from typing import Any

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

_MLX_IMPORT_ERROR = "EdgeHead requires MLX. Install with: pip install sparselink[mlx]"

IN_DIM = 6 + 36

__all__ = ["HAS_MLX", "IN_DIM", "EdgeHead", "edge_inputs"]


def _require_mlx() -> None:
    if not HAS_MLX:
        raise ImportError(_MLX_IMPORT_ERROR)


def edge_inputs(lg: Any, w: Any, E: Any) -> Any:
    """Build per-edge residual-head inputs from backbone logits/weights and pairwise E."""
    _require_mlx()
    N = lg.shape[0]
    off = (1.0 - mx.eye(N))[:, :, None]
    prob = mx.sigmoid(lg)
    s = mx.stack([lg / 4.0, w, prob], axis=-1)
    x = mx.concatenate(
        [s, mx.transpose(s, (1, 0, 2)), E, mx.transpose(E, (1, 0, 2))],
        axis=-1,
    )
    return x * off


if HAS_MLX:

    class EdgeHead(nn.Module):  # type: ignore[misc]
        def __init__(
            self,
            in_dim: int = IN_DIM,
            hidden: int = 64,
            n_hidden_layers: int = 2,
        ) -> None:
            super().__init__()
            self.config = {
                "in_dim": in_dim,
                "hidden": hidden,
                "n_hidden_layers": n_hidden_layers,
            }
            dims = [in_dim] + [hidden] * n_hidden_layers
            self.layers = [
                nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
            ]
            self.out = nn.Linear(hidden, 2)
            self.out.weight = mx.zeros_like(self.out.weight)
            self.out.bias = mx.zeros_like(self.out.bias)

        def __call__(self, x: Any, lg: Any, w: Any) -> tuple[Any, Any]:
            h = x
            for layer in self.layers:
                h = nn.gelu(layer(h))
            delta = self.out(h)
            return lg + delta[:, :, 0], w + delta[:, :, 1]

else:

    class EdgeHead:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(_MLX_IMPORT_ERROR)
