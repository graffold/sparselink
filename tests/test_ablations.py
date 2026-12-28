"""CPU tests for swarm ablation utilities."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from sparselink.avici_grn.ablations.distill import (
    ranking_distill_loss_numpy,
    teacher_rank_from_scores,
)
from sparselink.avici_grn.ablations.edge_head import IN_DIM, EdgeHead
from sparselink.avici_grn.ablations.qnorm_features import apply_sym, transform_qnorm
from sparselink.avici_grn.ablations.richer_sc_sim import (
    ACT_AND,
    ACT_OR,
    build_richer_params,
    eval_combinatorial_rate,
    generate_richer_graph,
    simulate_richer_sc_example,
)
from sparselink.avici_grn.ablations.spike_features import compute_spike_channels
from sparselink.avici_grn.pairwise_model import HAS_MLX


def test_qnorm_shape_and_constant_gene() -> None:
    Y = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 5.0, 5.0, 5.0],
            [0.0, 1.0, 0.0, 2.0],
        ]
    )
    q = transform_qnorm(Y)
    assert q.shape == Y.shape
    np.testing.assert_allclose(q[1], 0.0)
    assert np.all(np.isfinite(q))


def test_apply_sym_modes() -> None:
    pred = np.array([[0.0, 0.2, -0.8], [0.5, 0.0, 0.1], [-0.1, 0.4, 0.0]])
    directed = apply_sym(pred, "directed")
    np.testing.assert_allclose(directed, pred)
    mean = apply_sym(pred, "sym_mean")
    assert mean[0, 1] == pytest.approx(0.5 * (0.2 + 0.5))
    mx = apply_sym(pred, "sym_max")
    assert mx[0, 1] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        apply_sym(pred, "nope")


def test_spike_channels_shape_and_zero_diagonal() -> None:
    rng = np.random.default_rng(0)
    Y = rng.normal(size=(6, 15))
    ch = compute_spike_channels(Y)
    assert ch.shape == (6, 6, 11)
    np.testing.assert_allclose(ch[np.arange(6), np.arange(6), :], 0.0)


def test_richer_simulator_finite_orientation_and_large_m() -> None:
    rng = np.random.default_rng(9)
    A, topo = generate_richer_graph(8, rng, topology="ffl_motif")
    np.testing.assert_allclose(np.diag(A), 0.0)
    assert np.any(A != 0)
    Y, P, A2, meta = simulate_richer_sc_example(
        rng, n_nodes=8, topology="modular_fate", n_samples=2000, obs_mode="umi_counts"
    )
    assert P is None
    assert Y.shape == (8, 2000)
    assert np.all(np.isfinite(Y))
    assert float(np.max(Y)) <= 1e5
    np.testing.assert_allclose(np.diag(A2), 0.0)
    assert meta["n_samples"] == 2000
    assert topo == "ffl_motif"


def test_and_or_gates_behave() -> None:
    A = np.zeros((4, 4), dtype=np.float32)
    A[2, 0] = 1.0
    A[2, 1] = 1.0
    A[3, 0] = 1.0
    A[3, 1] = 1.0
    params = build_richer_params(A, "test", np.random.default_rng(1))
    params.act_gate[2] = ACT_AND
    params.act_gate[3] = ACT_OR
    params.act_k[:] = 0.5
    params.act_h[:] = 4.0
    X_both = np.array([[2.0], [2.0], [0.1], [0.1]])
    X_one = np.array([[2.0], [0.0], [0.1], [0.1]])
    g_both = eval_combinatorial_rate(X_both, params)
    g_one = eval_combinatorial_rate(X_one, params)
    assert g_both[2, 0] > g_one[2, 0]
    assert g_one[3, 0] > g_one[2, 0]


def test_distillation_loss_finite_and_scale_invariant() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 5))
    teacher = teacher_rank_from_scores(rng.normal(size=(5, 5)))
    loss = ranking_distill_loss_numpy(logits, teacher)
    loss_scaled = ranking_distill_loss_numpy(3.0 * logits, teacher)
    assert np.isfinite(loss)
    assert loss == pytest.approx(loss_scaled, rel=1e-5, abs=1e-5)


def test_ablation_modules_never_import_ood_loaders() -> None:
    import sparselink.avici_grn.ablations.distill as distill
    import sparselink.avici_grn.ablations.qnorm_features as qnorm
    import sparselink.avici_grn.ablations.richer_sc_sim as richer
    import sparselink.avici_grn.ablations.spike_features as spike

    for mod in (distill, qnorm, richer, spike):
        source = inspect.getsource(mod)
        for banned in (
            "gs_loader",
            "GsBenchmarkLoader",
            "load_dream4",
            "load_beeline",
            "sparselink.bench.dream4",
            "sparselink.bench.beeline",
        ):
            assert banned not in source


def test_edge_head_import_guard_without_requiring_forward() -> None:
    assert IN_DIM == 42
    if not HAS_MLX:
        with pytest.raises(ImportError):
            EdgeHead()
