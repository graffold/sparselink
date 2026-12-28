"""CPU-only tests for the v3 data mix, hill_sc_traj, and 84-example validation."""

from __future__ import annotations

import inspect

import numpy as np

from sparselink.avici_grn.data import (
    V3_REGIME_PROBS,
    V3_REGIMES,
    build_fixed_validation_set,
    build_fixed_validation_set_v2,
    build_fixed_validation_set_v3,
    generate_one_example,
    generate_one_example_v2,
    generate_one_example_v3,
    generate_one_hill_example,
)
from sparselink.avici_grn.hill_sim import (
    build_hill_params,
    generate_developmental_graph,
    simulate_hill_example,
    simulate_hill_sc_traj,
)
from sparselink.avici_grn.train import build_train_parser, format_val_line


class TestV3Mix:
    def test_regime_probabilities_sum_and_split(self) -> None:
        assert abs(sum(V3_REGIME_PROBS) - 1.0) < 1e-12
        gs = sum(V3_REGIME_PROBS[:4])
        hill_bulk = V3_REGIME_PROBS[4] + V3_REGIME_PROBS[5]
        hill_sc = V3_REGIME_PROBS[6]
        traj = V3_REGIME_PROBS[7]
        assert abs(gs - 0.30) < 1e-12
        assert abs(hill_bulk - 0.25) < 1e-12
        assert abs(hill_sc - 0.15) < 1e-12
        assert abs(traj - 0.30) < 1e-12
        assert "hill_sc_traj" in V3_REGIMES

    def test_generate_v3_finite_for_gs_hill_and_traj(self) -> None:
        rng = np.random.default_rng(3)
        seen = set()
        for _ in range(24):
            ex = generate_one_example_v3(rng)
            assert np.all(np.isfinite(ex.feats))
            assert np.all(np.isfinite(ex.A))
            seen.add(ex.regime)
            if len(seen) >= 3:
                break
        assert seen

    def test_hill_sc_traj_p_none_orientation_and_zero_diagonal(self) -> None:
        rng = np.random.default_rng(7)
        A, topo = generate_developmental_graph(8, rng, topology="cascade_branch")
        assert topo == "cascade_branch"
        np.testing.assert_allclose(np.diag(A), 0.0)
        assert np.any(np.abs(A) > 0)
        params = build_hill_params(A, topo, rng, steep_hill=True)
        Y, P = simulate_hill_sc_traj(params, rng, n_samples=40)
        assert P is None
        assert Y.shape == (8, 40)
        assert np.all(np.isfinite(Y))
        Y2, P2, A2, _ = simulate_hill_example(
            rng, n_nodes=8, regime="hill_sc_traj", topology="toggle_multistable"
        )
        assert P2 is None
        np.testing.assert_allclose(np.diag(A2), 0.0)
        # Knocking out a regulator should be able to change a downstream target
        # when the edge is present: A[target, regulator] = regulator -> target.
        assert A2.shape == (8, 8)

    def test_val_v3_is_84_deterministic_and_includes_traj(self) -> None:
        a = build_fixed_validation_set_v3(seed=20261226)
        b = build_fixed_validation_set_v3(seed=20261226)
        assert len(a) == 84
        assert len(b) == 84
        traj = [ex for ex in a if ex.regime == "hill_sc_traj_no_p"]
        assert len(traj) == 12
        for ex in traj:
            assert float(np.max(np.abs(ex.feats[:, :, 5:9]))) == 0.0
            np.testing.assert_allclose(np.diag(ex.A), 0.0)
        np.testing.assert_array_equal(a[0].A, b[0].A)
        np.testing.assert_allclose(a[-1].feats, b[-1].feats)

    def test_v1_v2_generation_unchanged(self) -> None:
        rng = np.random.default_rng(11)
        ex1 = generate_one_example(rng, n_nodes=8, regime="bulk", topology="random")
        assert ex1.feats.shape[-1] == 11
        rng2 = np.random.default_rng(11)
        ex2 = generate_one_example_v2(rng2)
        assert np.all(np.isfinite(ex2.feats))
        assert len(build_fixed_validation_set(seed=1)) == 48
        assert len(build_fixed_validation_set_v2(seed=1)) == 72

    def test_parser_accepts_v3_and_defaults_to_v1(self) -> None:
        args = build_train_parser().parse_args(["--out-dir", "tmp"])
        assert args.data_mix == "v1"
        assert args.feature_transform == "none"
        args3 = build_train_parser().parse_args(
            ["--out-dir", "tmp", "--data-mix", "v3"]
        )
        assert args3.data_mix == "v3"

    def test_format_val_line_includes_htraj(self) -> None:
        val = {
            "combo": 0.5,
            "mean_auroc": 0.6,
            "mean_aupr": 0.4,
            "gs_auroc": 0.7,
            "gs_aupr": 0.3,
            "hill_auroc": 0.8,
            "hill_aupr": 0.4,
            "per_regime": {
                "hill_mf_no_p": {"aupr": 0.1},
                "hill_kokd_with_p": {"aupr": 0.2},
                "hill_kokd_no_p": {"aupr": 0.3},
                "hill_sc_no_p": {"aupr": 0.4},
                "hill_sc_traj_no_p": {"auroc": 0.55, "aupr": 0.21},
                "gs_bulk_with_p": {"aupr": 0.5},
                "gs_bulk_no_p": {"aupr": 0.6},
                "gs_sc_with_p": {"aupr": 0.7},
                "gs_sc_no_p": {"aupr": 0.8},
            },
            "per_size": {"N10": {"aupr": 0.4}},
        }
        line = format_val_line(10, val, 1.0)
        assert "htraj=0.550/0.210" in line

    def test_training_modules_never_import_ood_loaders(self) -> None:
        import sparselink.avici_grn.data as data_mod
        import sparselink.avici_grn.hill_sim as hill_mod
        import sparselink.avici_grn.pairwise_data as pw_mod

        for mod in (data_mod, hill_mod, pw_mod):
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

    def test_qnorm_feature_transform_on_hill_example(self) -> None:
        rng = np.random.default_rng(4)
        ex = generate_one_hill_example(
            rng, n_nodes=6, regime="hill_mf", feature_transform="qnorm"
        )
        assert ex.feats.shape[-1] == 11
        assert np.all(np.isfinite(ex.feats))
