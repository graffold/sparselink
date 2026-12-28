"""CPU and MLX-guarded tests for PairwiseGRNModel and 18-channel features."""

from __future__ import annotations

import numpy as np
import pytest

from sparselink.avici_grn.ablations.spike_features import (
    SPIKE_FEAT_DIM,
    compute_spike_pairwise_features,
)
from sparselink.avici_grn.pairwise_data import generate_hill_pairwise
from sparselink.avici_grn.pairwise_features import (
    PAIRWISE_FEAT_DIM,
    compute_pairwise_features,
)
from sparselink.avici_grn.pairwise_model import HAS_MLX, PairwiseGRNConfig
from sparselink.avici_grn.pairwise_train import build_train_parser


def test_pairwise_feature_shape_finite_diagonal_and_p_none() -> None:
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(7, 18))
    E = compute_pairwise_features(Y, None)
    assert E.shape == (7, 7, PAIRWISE_FEAT_DIM)
    assert np.all(np.isfinite(E))
    np.testing.assert_allclose(E[np.arange(7), np.arange(7), :], 0.0)
    np.testing.assert_allclose(E[:, :, 8], 0.0)
    np.testing.assert_allclose(E[:, :, 12:14], 0.0)


def test_pairwise_orientation_with_perturbation() -> None:
    N, M = 4, 16
    Y = np.ones((N, M), dtype=np.float64)
    P = np.zeros((N, M), dtype=np.float64)
    P[0, :8] = -1.0
    Y[0, :8] = 0.0
    Y[1, :8] = 0.0
    E = compute_pairwise_features(Y, P)
    assert abs(float(E[1, 0, 9])) >= abs(float(E[0, 1, 9]))


def test_spike_mode_has_29_channels() -> None:
    rng = np.random.default_rng(2)
    Y = rng.normal(size=(5, 20))
    E = compute_spike_pairwise_features(Y, None)
    assert E.shape == (5, 5, SPIKE_FEAT_DIM)
    assert SPIKE_FEAT_DIM == 29
    np.testing.assert_allclose(E[np.arange(5), np.arange(5), :], 0.0)


def test_pairwise_example_generation() -> None:
    rng = np.random.default_rng(5)
    ex = generate_hill_pairwise(rng, n_nodes=6, regime="hill_mf")
    assert ex.E.shape == (6, 6, 18)
    assert np.all(np.isfinite(ex.E))


def test_pairwise_parser_defaults() -> None:
    args = build_train_parser().parse_args(["--out-dir", "tmp"])
    assert args.feature_set == "pairwise18"
    assert args.steps == 3000


@pytest.mark.skipif(not HAS_MLX, reason="MLX is required for PairwiseGRNModel tests")
def test_pairwise_forward_param_count_and_checkpoint(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import mlx.core as mx

    from sparselink.avici_grn.pairwise_model import PairwiseGRNModel, count_parameters
    from sparselink.avici_grn.pairwise_train import save_pairwise_checkpoint

    cfg = PairwiseGRNConfig()
    model = PairwiseGRNModel(cfg)
    assert count_parameters(model) == 1_108_994
    E = mx.array(np.zeros((5, 5, 18), dtype=np.float32))
    logits, weights = model(E)
    mx.eval(logits, weights)
    assert tuple(logits.shape) == (5, 5)
    save_pairwise_checkpoint(model, tmp_path / "ckpt", {"step": 0})
    assert (tmp_path / "ckpt" / "weights.safetensors").exists()
