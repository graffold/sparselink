"""Checkpoint I/O for AVICI-style GRN models.

Format matches the standalone trainer: ``config.json`` plus
``weights.safetensors`` (and optional ``meta.json``). Existing
``avici_grn_v1/best_auroc`` and ``best_combo`` directories load directly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sparselink.avici_grn.config import AviciGRNConfig
from sparselink.avici_grn.model import HAS_MLX, AviciGRNModel

__all__ = [
    "checkpoint_dir",
    "save_avici_grn_checkpoint",
    "load_avici_grn_checkpoint",
]

_MLX_IMPORT_ERROR = (
    "avici_grn checkpoints require MLX. Install with: pip install sparselink[mlx]"
)


def _require_mlx() -> Any:
    if not HAS_MLX:
        raise ImportError(_MLX_IMPORT_ERROR)
    import mlx.core as mx
    import mlx.utils as mx_utils

    return mx, mx_utils


def checkpoint_dir(path: str | Path) -> Path:
    """Resolve a checkpoint directory from a directory or weights file."""
    p = Path(path)
    if p.is_file():
        return p.parent
    return p


def save_avici_grn_checkpoint(
    model: Any,
    directory: str | Path,
    config: AviciGRNConfig | dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Write ``weights.safetensors``, ``config.json``, and optional ``meta.json``."""
    mx, mx_utils = _require_mlx()
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    weights = dict(mx_utils.tree_flatten(model.parameters()))
    mx.save_safetensors(str(out / "weights.safetensors"), weights)
    if config is None:
        cfg = model.config
        payload = cfg.to_dict() if isinstance(cfg, AviciGRNConfig) else dict(cfg)
    elif isinstance(config, AviciGRNConfig):
        payload = config.to_dict()
    else:
        payload = dict(config)
    (out / "config.json").write_text(json.dumps(payload, indent=2))
    if meta is not None:
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out


def load_avici_grn_checkpoint(
    path: str | Path,
) -> tuple[Any, AviciGRNConfig]:
    """Load an AviciGRNModel and config from a checkpoint directory or file."""
    _require_mlx()
    directory = checkpoint_dir(path)
    config_path = directory / "config.json"
    weights_path = directory / "weights.safetensors"
    if Path(path).is_file() and Path(path).suffix == ".safetensors":
        weights_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"missing checkpoint config: {config_path}")
    if not weights_path.exists():
        raise FileNotFoundError(f"missing checkpoint weights: {weights_path}")
    raw = json.loads(config_path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path} must contain a JSON object")
    config = AviciGRNConfig.from_dict(raw)
    model = AviciGRNModel(config)
    model.load_weights(str(weights_path))
    model.eval()
    return model, config
