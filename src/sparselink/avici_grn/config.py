"""Architecture config for the AVICI-style GRN transformer.

Kept free of MLX so checkpoints can be inspected on CPU-only machines.
Field names and defaults match the standalone ``avici_grn`` trainer so
``config.json`` files load with zero conversion.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

from sparselink.avici_grn.features import FEATURE_DIM


@dataclass
class AviciGRNConfig:
    in_dim: int = FEATURE_DIM
    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 688
    n_layers: int = 6
    d_pair_embed: int = 128
    n_pair_heads: int = 8
    d_pair_head: int = 32
    d_pair_hidden: int = 64
    n_pair_layers: int = 1
    n_pair_attn_heads: int = 4
    compute_dtype: str = "bfloat16"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AviciGRNConfig:
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in allowed})
