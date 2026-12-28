"""CPU tests for pairwise edge priors."""

from __future__ import annotations

import numpy as np
import pytest

from sparselink.avici_grn.edge_priors import EDGE_PRIOR_DIM, compute_edge_priors


def test_shape_finite_zero_diagonal() -> None:
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(6, 20))
    E = compute_edge_priors(Y, None)
    assert E.shape == (6, 6, EDGE_PRIOR_DIM)
    assert np.all(np.isfinite(E))
    np.testing.assert_allclose(E[np.arange(6), np.arange(6), :], 0.0)


def test_p_none_zeros_perturbation_channels() -> None:
    rng = np.random.default_rng(1)
    Y = rng.normal(size=(5, 12))
    E = compute_edge_priors(Y, None)
    np.testing.assert_allclose(E[:, :, 8], 0.0)
    np.testing.assert_allclose(E[:, :, 9], 0.0)


def test_orientation_on_perturbation_response() -> None:
    """A strong knockout of regulator 0 should move target 1, so E[1, 0] is directed."""
    N, M = 4, 16
    Y = np.zeros((N, M), dtype=np.float64)
    P = np.zeros((N, M), dtype=np.float64)
    Y[0, :] = 1.0
    Y[1, :] = 1.0
    # First half: knockout gene 0, target 1 drops.
    P[0, :8] = -1.0
    Y[0, :8] = 0.0
    Y[1, :8] = 0.0
    E = compute_edge_priors(Y, P)
    assert E.shape[-1] == 10
    assert abs(float(E[1, 0, 9])) > abs(float(E[0, 1, 9]))


def test_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError):
        compute_edge_priors(np.ones(3))
    with pytest.raises(ValueError):
        compute_edge_priors(np.ones((3, 4)), np.ones((3, 5)))
