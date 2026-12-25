"""AVICI-style raw-matrix 2D alternating-attention transformer for GRN inference."""

from sparselink.avici_grn.checkpoint import (
    load_avici_grn_checkpoint,
    save_avici_grn_checkpoint,
)
from sparselink.avici_grn.config import AviciGRNConfig
from sparselink.avici_grn.data import (
    AsyncSyntheticStream,
    GRNExample,
    build_fixed_validation_set,
    generate_one_example,
)
from sparselink.avici_grn.features import FEATURE_DIM, build_raw_matrix_features
from sparselink.avici_grn.losses import avici_grn_loss
from sparselink.avici_grn.model import HAS_MLX, AviciGRNModel, count_parameters

__all__ = [
    "FEATURE_DIM",
    "HAS_MLX",
    "AviciGRNConfig",
    "AviciGRNModel",
    "AsyncSyntheticStream",
    "GRNExample",
    "avici_grn_loss",
    "build_fixed_validation_set",
    "build_raw_matrix_features",
    "count_parameters",
    "generate_one_example",
    "load_avici_grn_checkpoint",
    "save_avici_grn_checkpoint",
]
