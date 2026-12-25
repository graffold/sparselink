"""Raw-Matrix 2D Alternating-Attention Transformer (AVICI-style) in MLX.

Orientation convention (matching GeneSPIDER / sparselink):
  G = -pinv(A), Y = G @ P + E  =>  A @ X = -P
  Row i = target gene i, Column j = regulator/source gene j.
  A[i, j] is the directed edge j -> i.
  Diagonal is masked to 0 (no self-loops).
"""

from __future__ import annotations

import math
from typing import Any

from sparselink.avici_grn.config import AviciGRNConfig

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

_MLX_IMPORT_ERROR = "avici_grn requires MLX. Install with: pip install sparselink[mlx]"

__all__ = [
    "HAS_MLX",
    "AviciGRNConfig",
    "AviciGRNModel",
    "count_parameters",
]


def _require_mlx() -> None:
    if not HAS_MLX:
        raise ImportError(_MLX_IMPORT_ERROR)


def _resolve_dtype(name: str) -> Any:
    _require_mlx()
    if name == "bfloat16":
        return mx.bfloat16
    if name == "float16":
        return mx.float16
    return mx.float32


if HAS_MLX:

    class FastMHSA(nn.Module):  # type: ignore[misc]
        """Multi-head self-attention using mx.fast.scaled_dot_product_attention."""

        def __init__(self, d_model: int, n_heads: int) -> None:
            super().__init__()
            if d_model % n_heads != 0:
                raise ValueError("d_model must be divisible by n_heads")
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads
            self.scale = 1.0 / math.sqrt(self.head_dim)
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)

        def __call__(self, x: Any, compute_dtype: Any) -> Any:
            # x: (B, L, D)
            B, L, D = x.shape
            x_c = x.astype(compute_dtype)
            w_qkv = self.qkv.weight.astype(compute_dtype)
            qkv = x_c @ w_qkv.T
            q, k, v = mx.split(qkv, 3, axis=-1)
            q = q.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(B, L, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
            attn = attn.transpose(0, 2, 1, 3).reshape(B, L, D)
            w_out = self.out_proj.weight.astype(compute_dtype)
            out = attn @ w_out.T
            return out.astype(mx.float32)

    class SwiGLU(nn.Module):  # type: ignore[misc]
        """SwiGLU feed-forward block with optional low-precision compute."""

        def __init__(self, d_model: int, d_ff: int) -> None:
            super().__init__()
            self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
            self.w_down = nn.Linear(d_ff, d_model, bias=False)

        def __call__(self, x: Any, compute_dtype: Any) -> Any:
            x_c = x.astype(compute_dtype)
            gu = x_c @ self.w_gate_up.weight.astype(compute_dtype).T
            g, u = mx.split(gu, 2, axis=-1)
            h = nn.silu(g) * u
            out = h @ self.w_down.weight.astype(compute_dtype).T
            return out.astype(mx.float32)

    class Alternating2DBlock(nn.Module):  # type: ignore[misc]
        """One AVICI-style 2D block: Sample-axis MHSA+MLP, then Gene-axis MHSA+MLP."""

        def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
            super().__init__()
            # Sub-block A: Sample/Cell attention (across axis M, batch=N)
            self.norm_s_attn = nn.RMSNorm(d_model)
            self.sample_attn = FastMHSA(d_model, n_heads)
            self.norm_s_mlp = nn.RMSNorm(d_model)
            self.sample_mlp = SwiGLU(d_model, d_ff)

            # Sub-block B: Gene attention (across axis N, batch=M)
            self.norm_g_attn = nn.RMSNorm(d_model)
            self.gene_attn = FastMHSA(d_model, n_heads)
            self.norm_g_mlp = nn.RMSNorm(d_model)
            self.gene_mlp = SwiGLU(d_model, d_ff)

        def __call__(self, h: Any, compute_dtype: Any) -> Any:
            # h: (N, M, D) in float32
            # A. Sample attention (batch=N, seq=M)
            h = h + self.sample_attn(self.norm_s_attn(h), compute_dtype)
            h = h + self.sample_mlp(self.norm_s_mlp(h), compute_dtype)

            # B. Gene attention (batch=M, seq=N)
            ht = mx.swapaxes(h, 0, 1)
            ht = ht + self.gene_attn(self.norm_g_attn(ht), compute_dtype)
            ht = ht + self.gene_mlp(self.norm_g_mlp(ht), compute_dtype)
            return mx.swapaxes(ht, 0, 1)

    class AxialPairBlock(nn.Module):  # type: ignore[misc]
        """Lightweight axial pair-refiner block on (N, N, d_pair)."""

        def __init__(self, d_pair: int, n_heads: int) -> None:
            super().__init__()
            self.norm_row = nn.RMSNorm(d_pair)
            self.row_attn = FastMHSA(d_pair, n_heads)
            self.norm_col = nn.RMSNorm(d_pair)
            self.col_attn = FastMHSA(d_pair, n_heads)
            self.norm_mlp = nn.RMSNorm(d_pair)
            self.mlp = SwiGLU(d_pair, d_pair * 2)

        def __call__(self, p: Any, compute_dtype: Any) -> Any:
            # p: (N, N, d_pair) — rows are targets i, cols are regulators j
            p = p + self.row_attn(self.norm_row(p), compute_dtype)
            pt = mx.swapaxes(p, 0, 1)
            pt = pt + self.col_attn(self.norm_col(pt), compute_dtype)
            p = mx.swapaxes(pt, 0, 1)
            p = p + self.mlp(self.norm_mlp(p), compute_dtype)
            return p

    class AviciGRNModel(nn.Module):  # type: ignore[misc]
        """Raw-matrix 2D alternating-attention transformer for directed GRN inference."""

        def __init__(self, config: AviciGRNConfig | None = None) -> None:
            super().__init__()
            self.config = config or AviciGRNConfig()
            c = self.config

            # Input projection
            self.in_proj = nn.Linear(c.in_dim, c.d_model)
            self.in_norm = nn.LayerNorm(c.d_model)

            # 2D Alternating-Attention backbone
            self.layers = [
                Alternating2DBlock(c.d_model, c.n_heads, c.d_ff)
                for _ in range(c.n_layers)
            ]
            self.final_norm = nn.RMSNorm(c.d_model)

            # Readout 1: Sample-pooled asymmetric gene embeddings
            self.attn_pool_score = nn.Linear(c.d_model, 1)
            self.pool_norm = nn.LayerNorm(3 * c.d_model)
            # V = target gene representation (row i), U = regulator/source representation (col j)
            self.target_proj = nn.Linear(3 * c.d_model, c.d_pair_embed)
            self.source_proj = nn.Linear(3 * c.d_model, c.d_pair_embed)

            # Readout 2: Cross-sample bilinear interaction (target i x regulator j averaged over M)
            self.pair_q = nn.Linear(
                c.d_model, c.n_pair_heads * c.d_pair_head, bias=False
            )
            self.pair_k = nn.Linear(
                c.d_model, c.n_pair_heads * c.d_pair_head, bias=False
            )

            # Pairwise fusion + optional axial refiner + output head
            pair_in_dim = 3 * c.d_pair_embed + c.n_pair_heads
            self.pair_in = nn.Linear(pair_in_dim, c.d_pair_hidden)
            self.pair_layers = [
                AxialPairBlock(c.d_pair_hidden, c.n_pair_attn_heads)
                for _ in range(c.n_pair_layers)
            ]
            self.pair_out_norm = nn.LayerNorm(c.d_pair_hidden)
            self.pair_out_mlp = nn.Linear(c.d_pair_hidden, c.d_pair_hidden)
            self.head = nn.Linear(c.d_pair_hidden, 2)

        def __call__(self, x: Any) -> tuple[Any, Any]:
            """Forward pass.

            Args:
                x: (N, M, in_dim) float32 feature tensor.

            Returns:
                edge_logits: (N, N) float32, diagonal masked to 0.
                signed_weights: (N, N) float32, diagonal masked to 0.
                Entry [i, j] corresponds to directed edge j -> i (A[i, j]).
            """
            c = self.config
            compute_dtype = _resolve_dtype(c.compute_dtype)
            N, M, _ = x.shape

            h = self.in_norm(self.in_proj(x))
            for layer in self.layers:
                h = layer(h, compute_dtype)
            h = self.final_norm(h)

            # 1. Sample pooling over axis M -> (N, 3 * d_model)
            h_mean = mx.mean(h, axis=1)
            h_max = mx.max(h, axis=1)
            pool_logits = self.attn_pool_score(h)  # (N, M, 1)
            pool_weights = mx.softmax(pool_logits, axis=1)
            h_attn = mx.sum(h * pool_weights, axis=1)
            g_emb = self.pool_norm(mx.concatenate([h_mean, h_max, h_attn], axis=-1))

            # Target i (rows) and Source/Regulator j (cols)
            V = self.target_proj(g_emb)  # (N, d_pair_embed)
            U = self.source_proj(g_emb)  # (N, d_pair_embed)

            # 2. Cross-sample bilinear interaction: B[i, j, h] = mean_m (Q_i,m,h . K_j,m,h) / sqrt(d)
            h_c = h.astype(compute_dtype)
            q_s = (h_c @ self.pair_q.weight.astype(compute_dtype).T).reshape(
                N, M, c.n_pair_heads, c.d_pair_head
            )
            k_s = (h_c @ self.pair_k.weight.astype(compute_dtype).T).reshape(
                N, M, c.n_pair_heads, c.d_pair_head
            )
            # Transpose to (H_p, N, M * D_p) for a single fast batched matmul
            q_flat = q_s.transpose(2, 0, 1, 3).reshape(
                c.n_pair_heads, N, M * c.d_pair_head
            )
            k_flat = k_s.transpose(2, 0, 1, 3).reshape(
                c.n_pair_heads, N, M * c.d_pair_head
            )
            scale = 1.0 / (float(M) * math.sqrt(float(c.d_pair_head)))
            bilin = (q_flat @ k_flat.transpose(0, 2, 1)).astype(mx.float32) * scale
            bilin = bilin.transpose(1, 2, 0)  # (N, N, n_pair_heads)

            # 3. Pairwise fusion: [V_i, U_j, V_i * U_j, bilin[i, j]]
            V_i = mx.broadcast_to(V[:, None, :], (N, N, c.d_pair_embed))
            U_j = mx.broadcast_to(U[None, :, :], (N, N, c.d_pair_embed))
            pair_feat = mx.concatenate([V_i, U_j, V_i * U_j, bilin], axis=-1)

            p = nn.gelu(self.pair_in(pair_feat))
            for p_layer in self.pair_layers:
                p = p_layer(p, compute_dtype)
            p = nn.gelu(self.pair_out_mlp(self.pair_out_norm(p)))
            out = self.head(p)  # (N, N, 2)

            off_mask = 1.0 - mx.eye(N, dtype=mx.float32)
            edge_logits = out[:, :, 0] * off_mask
            signed_weights = out[:, :, 1] * off_mask
            return edge_logits, signed_weights

else:

    class AviciGRNModel:  # type: ignore[no-redef]
        """Placeholder that raises if MLX is unavailable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(_MLX_IMPORT_ERROR)


def count_parameters(model: Any) -> int:
    _require_mlx()
    return int(sum(v.size for _, v in mlx_utils.tree_flatten(model.parameters())))
