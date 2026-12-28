"""Permutation-equivariant Pairwise-Matrix GRN Transformer in MLX."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

mx: Any
nn: Any
mlx_utils: Any
try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.utils as mlx_utils

    HAS_MLX = True
except ImportError:
    mx = None
    nn = None
    mlx_utils = None
    HAS_MLX = False

_MLX_IMPORT_ERROR = (
    "PairwiseGRNModel requires MLX. Install with: pip install sparselink[mlx]"
)

__all__ = [
    "HAS_MLX",
    "PairwiseGRNConfig",
    "PairwiseGRNModel",
    "count_parameters",
]


@dataclass
class PairwiseGRNConfig:
    in_dim: int = 18
    d_model: int = 96
    n_layers: int = 6
    n_heads: int = 4
    d_tri: int = 48
    ffn_mult: int = 2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PairwiseGRNConfig:
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in allowed})


def _require_mlx() -> None:
    if not HAS_MLX:
        raise ImportError(_MLX_IMPORT_ERROR)


if HAS_MLX:

    class TriangleUpdate(nn.Module):  # type: ignore[misc]
        """Directed path + common-regulator + co-target triangle updates."""

        def __init__(self, d_model: int, d_tri: int) -> None:
            super().__init__()
            self.norm_in = nn.LayerNorm(d_model)
            self.proj_a = nn.Linear(d_model, d_tri)
            self.gate_a = nn.Linear(d_model, d_tri)
            self.proj_b = nn.Linear(d_model, d_tri)
            self.gate_b = nn.Linear(d_model, d_tri)
            self.norm_out = nn.LayerNorm(3 * d_tri)
            self.out_proj = nn.Linear(3 * d_tri, d_model)
            self.out_gate = nn.Linear(d_model, d_model)

        def __call__(self, z: Any, off_mask: Any) -> Any:
            N = z.shape[0]
            scale = 1.0 / math.sqrt(max(N, 1))
            h = self.norm_in(z) * off_mask
            a = self.proj_a(h) * mx.sigmoid(self.gate_a(h)) * off_mask
            b = self.proj_b(h) * mx.sigmoid(self.gate_b(h)) * off_mask
            at = mx.transpose(a, (2, 0, 1))
            bt = mx.transpose(b, (2, 0, 1))
            t_path = mx.matmul(at, bt) * scale
            t_creg = mx.matmul(at, mx.transpose(bt, (0, 2, 1))) * scale
            t_ctgt = mx.matmul(mx.transpose(at, (0, 2, 1)), bt) * scale
            tri = mx.concatenate(
                [
                    mx.transpose(t_path, (1, 2, 0)),
                    mx.transpose(t_creg, (1, 2, 0)),
                    mx.transpose(t_ctgt, (1, 2, 0)),
                ],
                axis=-1,
            )
            out = self.out_proj(self.norm_out(tri)) * mx.sigmoid(self.out_gate(h))
            return out * off_mask

    class AxialSelfAttention(nn.Module):  # type: ignore[misc]
        def __init__(self, d_model: int, n_heads: int) -> None:
            super().__init__()
            if d_model % n_heads != 0:
                raise ValueError("d_model must be divisible by n_heads")
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.scale = 1.0 / math.sqrt(self.head_dim)
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.out = nn.Linear(d_model, d_model)

        def __call__(self, x: Any) -> Any:
            B, L, D = x.shape
            qkv = self.qkv(x).reshape(B, L, 3, self.n_heads, self.head_dim)
            q = mx.transpose(qkv[:, :, 0], (0, 2, 1, 3))
            k = mx.transpose(qkv[:, :, 1], (0, 2, 1, 3))
            v = mx.transpose(qkv[:, :, 2], (0, 2, 1, 3))
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
            attn = mx.transpose(attn, (0, 2, 1, 3)).reshape(B, L, D)
            return self.out(attn)

    class PairwiseBlock(nn.Module):  # type: ignore[misc]
        def __init__(self, cfg: PairwiseGRNConfig) -> None:
            super().__init__()
            D = cfg.d_model
            self.norm_t = nn.LayerNorm(D)
            self.trans_fc1 = nn.Linear(2 * D, D)
            self.trans_fc2 = nn.Linear(D, D)
            self.tri = TriangleUpdate(D, cfg.d_tri)
            self.norm_row = nn.LayerNorm(D)
            self.attn_row = AxialSelfAttention(D, cfg.n_heads)
            self.norm_col = nn.LayerNorm(D)
            self.attn_col = AxialSelfAttention(D, cfg.n_heads)
            self.norm_ffn = nn.LayerNorm(D)
            self.ffn1 = nn.Linear(D, D * cfg.ffn_mult)
            self.ffn2 = nn.Linear(D * cfg.ffn_mult, D)

        def __call__(self, z: Any, off_mask: Any) -> Any:
            h = self.norm_t(z)
            h_cat = mx.concatenate([h, mx.transpose(h, (1, 0, 2))], axis=-1)
            z = (z + self.trans_fc2(nn.gelu(self.trans_fc1(h_cat)))) * off_mask
            z = (z + self.tri(z, off_mask)) * off_mask
            z = (z + self.attn_row(self.norm_row(z))) * off_mask
            zt = mx.transpose(self.norm_col(z), (1, 0, 2))
            z = (z + mx.transpose(self.attn_col(zt), (1, 0, 2))) * off_mask
            z = (z + self.ffn2(nn.gelu(self.ffn1(self.norm_ffn(z))))) * off_mask
            return z

    class PairwiseGRNModel(nn.Module):  # type: ignore[misc]
        def __init__(self, config: PairwiseGRNConfig | None = None) -> None:
            super().__init__()
            self.config = config or PairwiseGRNConfig()
            D = self.config.d_model
            self.in_proj = nn.Linear(2 * self.config.in_dim, D)
            self.in_norm = nn.LayerNorm(D)
            self.blocks = [
                PairwiseBlock(self.config) for _ in range(self.config.n_layers)
            ]
            self.out_norm = nn.LayerNorm(D)
            self.head_fc = nn.Linear(D, D)
            self.logit_head = nn.Linear(D, 1)
            self.weight_head = nn.Linear(D, 1)

        def __call__(self, E: Any) -> tuple[Any, Any]:
            N = E.shape[0]
            off_mask = (1.0 - mx.eye(N, dtype=mx.float32))[:, :, None]
            e_cat = mx.concatenate([E, mx.transpose(E, (1, 0, 2))], axis=-1)
            z = nn.gelu(self.in_norm(self.in_proj(e_cat))) * off_mask
            for blk in self.blocks:
                z = blk(z, off_mask)
            h = nn.gelu(self.head_fc(self.out_norm(z))) * off_mask
            off2d = off_mask[:, :, 0]
            logits = self.logit_head(h)[:, :, 0] * off2d
            weights = self.weight_head(h)[:, :, 0] * off2d
            return logits, weights

else:

    class PairwiseGRNModel:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(_MLX_IMPORT_ERROR)


def count_parameters(model: Any) -> int:
    _require_mlx()
    return int(sum(v.size for _, v in mlx_utils.tree_flatten(model.parameters())))
