"""CPU-only tests for Hill-kinetics simulation and the v2 data mix."""

from __future__ import annotations

import numpy as np
import pytest

from sparselink.avici_grn.data import (
    V2_REGIMES,
    VAL_V2_REGIMES,
    build_fixed_validation_set_v2,
    generate_one_example,
    generate_one_example_v2,
    generate_one_hill_example,
)
from sparselink.avici_grn.features import build_raw_matrix_features
from sparselink.avici_grn.hill_sim import (
    build_hill_params,
    generate_hill_graph,
    simulate_hill_example,
    simulate_hill_kokd,
    simulate_hill_mf,
    simulate_hill_sc,
)
from sparselink.avici_grn.train import build_train_parser, format_val_line


def _assert_finite_yp(Y: np.ndarray, P: np.ndarray | None, n_nodes: int) -> None:
    assert Y.shape[0] == n_nodes
    assert Y.ndim == 2
    assert np.all(np.isfinite(Y))
    if P is not None:
        assert P.shape == Y.shape
        assert np.all(np.isfinite(P))


class TestHillSim:
    def test_graph_orientation_zero_diagonal_and_topologies(self) -> None:
        rng = np.random.default_rng(0)
        for topo in ("hub_tf", "scalefree", "modular", "erdos_renyi"):
            A, used = generate_hill_graph(12, rng, topology=topo)
            assert used == topo
            assert A.shape == (12, 12)
            np.testing.assert_allclose(np.diag(A), 0.0)
            assert np.any(np.abs(A) > 0.0)
            # A[i, j] is j -> i: at least one off-diagonal entry exists.
            off = ~np.eye(12, dtype=bool)
            assert np.any(A[off] != 0.0)

    def test_deterministic_ko_follows_j_to_i(self) -> None:
        """Knocking out regulator j must move target i when A[i, j] != 0."""
        n = 6
        A = np.zeros((n, n), dtype=np.float32)
        A[1, 0] = 1.2  # gene 0 activates gene 1
        rng = np.random.default_rng(1)
        params = build_hill_params(A, "erdos_renyi", rng)
        Y, P = simulate_hill_kokd(params, rng, provide_p=True)
        assert P is not None
        _assert_finite_yp(Y, P, n)
        # KO block is the first N columns: P[j, j] = -1.
        np.testing.assert_allclose(np.diag(P[:, :n]), -1.0)
        # Target of the KO'd regulator should respond more than a non-target.
        delta_target = float(np.mean(np.abs(Y[1, :n])))
        delta_other = float(np.mean(np.abs(Y[3, :n])))
        assert delta_target >= delta_other
        # Orientation: the stored edge is column 0 -> row 1, not the transpose.
        assert A[1, 0] != 0.0
        assert A[0, 1] == 0.0

    def test_regimes_finite_with_and_without_p(self) -> None:
        rng = np.random.default_rng(2)
        A, topo = generate_hill_graph(10, rng, topology="hub_tf")
        params = build_hill_params(A, topo, rng)

        Y_mf, P_mf = simulate_hill_mf(params, rng, n_samples=16)
        assert P_mf is None
        _assert_finite_yp(Y_mf, P_mf, 10)

        Y_ko, P_ko = simulate_hill_kokd(params, rng, provide_p=True)
        _assert_finite_yp(Y_ko, P_ko, 10)
        assert P_ko is not None
        Y_ko0, P_none = simulate_hill_kokd(params, rng, provide_p=False)
        assert P_none is None
        _assert_finite_yp(Y_ko0, P_none, 10)

        Y_sc, P_sc = simulate_hill_sc(params, rng, n_samples=24)
        assert P_sc is None
        _assert_finite_yp(Y_sc, P_sc, 10)

        Y, P, A2, topo2 = simulate_hill_example(
            rng, n_nodes=8, regime="hill_mf", topology="modular"
        )
        assert P is None
        assert A2.shape == (8, 8)
        np.testing.assert_allclose(np.diag(A2), 0.0)
        _assert_finite_yp(Y, P, 8)
        assert topo2 == "modular"

        with pytest.raises(ValueError, match="Unknown Hill regime"):
            simulate_hill_example(rng, n_nodes=8, regime="nope")  # type: ignore[arg-type]


class TestV2DataMix:
    def test_v1_generate_still_includes_p(self) -> None:
        ex = generate_one_example(
            np.random.default_rng(3),
            n_nodes=10,
            regime="bulk",
            topology="random",
            iaa="low",
            snr=0.1,
            replicates=2,
        )
        assert ex.regime == "bulk"
        np.testing.assert_allclose(ex.feats[..., 8], 1.0)

    def test_drop_p_zeros_perturbation_channels(self) -> None:
        ex = generate_one_example(
            np.random.default_rng(4),
            n_nodes=10,
            regime="bulk",
            topology="random",
            drop_p=True,
            regime_label="gs_bulk_no_p",
            replicates=2,
            snr=0.1,
        )
        assert ex.regime == "gs_bulk_no_p"
        np.testing.assert_allclose(ex.feats[..., 5:9], 0.0)

    def test_v2_mix_emits_gene_spider_and_hill(self) -> None:
        rng = np.random.default_rng(5)
        seen: set[str] = set()
        saw_p = False
        saw_no_p = False
        for _ in range(24):
            ex = generate_one_example_v2(rng)
            seen.add(ex.regime)
            assert ex.feats.shape[0] == ex.n_nodes
            assert np.isfinite(ex.feats).all()
            if float(np.max(ex.feats[..., 8])) > 0.5:
                saw_p = True
            else:
                saw_no_p = True
        assert seen & set(V2_REGIMES)
        assert any(r.startswith("hill_") or r in V2_REGIMES for r in seen)
        assert saw_p and saw_no_p

    def test_val_v2_balanced_eight_regimes(self) -> None:
        examples = build_fixed_validation_set_v2(seed=7)
        assert len(examples) == 72
        counts = {label: 0 for label in VAL_V2_REGIMES}
        for ex in examples:
            assert ex.regime in counts
            counts[ex.regime] += 1
            feats = ex.feats
            if ex.regime.endswith("_no_p"):
                np.testing.assert_allclose(feats[..., 5:9], 0.0)
            elif ex.regime.endswith("_with_p"):
                np.testing.assert_allclose(feats[..., 8], 1.0)
        assert counts == {label: 9 for label in VAL_V2_REGIMES}

    def test_hill_example_wrapper(self) -> None:
        ex = generate_one_hill_example(
            np.random.default_rng(8),
            n_nodes=10,
            regime="hill_kokd",
            topology="scalefree",
            provide_p=True,
            regime_label="hill_kokd_with_p",
        )
        assert ex.regime == "hill_kokd_with_p"
        np.testing.assert_allclose(ex.feats[..., 8], 1.0)
        np.testing.assert_allclose(np.diag(ex.A), 0.0)


class TestV2TrainCli:
    def test_parser_keeps_v1_defaults_and_accepts_v2_flags(self) -> None:
        args = build_train_parser().parse_args(["--out-dir", "tmp"])
        assert args.data_mix == "v1"
        assert args.init_from is None
        args2 = build_train_parser().parse_args(
            ["--out-dir", "tmp", "--data-mix", "v2", "--init-from", "ckpt"]
        )
        assert args2.data_mix == "v2"
        assert args2.init_from == "ckpt"

    def test_format_val_line_v1_and_v2(self) -> None:
        v1 = {
            "combo": 0.5,
            "mean_auroc": 0.6,
            "mean_aupr": 0.4,
            "per_regime": {"bulk": {"auroc": 0.6, "aupr": 0.4}},
            "per_size": {"N10": {"auroc": 0.6, "aupr": 0.4}},
        }
        line = format_val_line(0, v1, 1.2)
        assert "combo=0.5000" in line
        v2 = {
            **v1,
            "gs_auroc": 0.7,
            "gs_aupr": 0.3,
            "hill_auroc": 0.8,
            "hill_aupr": 0.4,
            "per_regime": {
                "hill_mf_no_p": {"aupr": 0.1},
                "hill_kokd_with_p": {"aupr": 0.2},
                "hill_kokd_no_p": {"aupr": 0.3},
                "hill_sc_no_p": {"aupr": 0.4},
                "gs_bulk_with_p": {"aupr": 0.5},
                "gs_bulk_no_p": {"aupr": 0.6},
                "gs_sc_with_p": {"aupr": 0.7},
                "gs_sc_no_p": {"aupr": 0.8},
            },
        }
        line2 = format_val_line(10, v2, 2.0, ["BEST_COMBO"])
        assert "GS=0.700/0.300" in line2
        assert "BEST_COMBO" in line2

    def test_feature_builder_p_none_channels(self) -> None:
        Y = np.ones((4, 6))
        feats = build_raw_matrix_features(Y, None)
        np.testing.assert_allclose(feats[..., 5:9], 0.0)
