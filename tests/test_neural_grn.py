"""Offline tests for neural GRN features, curriculum, registry, and MLX paths."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

import sparselink.methods  # noqa: F401
from sparselink import get_method
from sparselink.bench.genespider import generate_grn, simulate_bulk
from sparselink.methods import neural_grn as neural_grn_mod
from sparselink.methods.neural_grn import HAS_MLX, NeuralGRNMethod
from sparselink.methods.neural_grn_features import (
    NODE_FEATURE_DIM,
    PAIR_FEATURE_DIM,
    build_grn_features,
)
from sparselink.mlx_train import (
    IAA_LEVELS,
    TOPOLOGIES,
    SyntheticCurriculum,
    build_eval_parser,
    build_train_parser,
    format_summary_table,
    grn_loss_numpy,
    sample_snr_l,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _toy_xy(
    n: int = 8, m: int = 24, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    A = generate_grn(n, topology="random", sparsity=0.3, iaa="low", seed=seed)
    data = simulate_bulk(A, snr_l_target=0.1, replicates=3, seed=seed)
    X = np.asarray(data.Y.T, dtype=float)
    y = np.asarray(data.P.T, dtype=float)
    if X.shape[0] < m:
        return X, y, A
    return X[:m], y[:m], A


class TestFeatureBuilder:
    def test_shapes_and_finite(self) -> None:
        X, y, _ = _toy_xy()
        feats = build_grn_features(X, y)
        n = X.shape[1]
        assert feats.pair.shape == (n, n, PAIR_FEATURE_DIM)
        assert feats.node.shape == (n, NODE_FEATURE_DIM)
        assert np.isfinite(feats.pair).all()
        assert np.isfinite(feats.node).all()

    def test_observational_without_y(self) -> None:
        X, _, _ = _toy_xy()
        feats = build_grn_features(X, None)
        assert feats.pair.shape[0] == X.shape[1]
        assert np.isfinite(feats.pair).all()

    def test_nan_inf_safety(self) -> None:
        X, y, _ = _toy_xy()
        X = X.copy()
        y = y.copy()
        X[0, 0] = np.nan
        X[1, 1] = np.inf
        y[2, 2] = -np.inf
        X[:, 3] = 0.0
        feats = build_grn_features(X, y)
        assert np.isfinite(feats.pair).all()
        assert np.isfinite(feats.node).all()

    def test_count_like_input(self) -> None:
        rng = np.random.default_rng(1)
        X = rng.integers(0, 200, size=(20, 6)).astype(float)
        y = np.tile(np.eye(6), (4, 1))[:20]
        feats = build_grn_features(X, y)
        assert np.isfinite(feats.pair).all()

    def test_permutation_equivariance(self) -> None:
        X, y, _ = _toy_xy(n=7, seed=2)
        rng = np.random.default_rng(3)
        perm = rng.permutation(X.shape[1])
        base = build_grn_features(X, y)
        permuted = build_grn_features(X[:, perm], y[:, perm])
        np.testing.assert_allclose(permuted.node, base.node[perm], atol=1e-10)
        np.testing.assert_allclose(
            permuted.pair, base.pair[np.ix_(perm, perm)], atol=1e-10
        )

        # Matrix form: column permutation X P^T with P[i, perm[i]] = 1.
        P = np.eye(X.shape[1])[:, perm]
        feats_p = build_grn_features(X @ P, y @ P)
        np.testing.assert_allclose(feats_p.node, P.T @ base.node, atol=1e-10)
        for c in range(PAIR_FEATURE_DIM):
            expected = P.T @ base.pair[:, :, c] @ P
            np.testing.assert_allclose(feats_p.pair[:, :, c], expected, atol=1e-10)

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError):
            build_grn_features(np.ones(4))
        with pytest.raises(ValueError):
            build_grn_features(np.ones((5, 1)))
        with pytest.raises(ValueError):
            build_grn_features(np.ones((1, 4)))
        with pytest.raises(ValueError):
            build_grn_features(np.ones((5, 4)), np.ones((5, 3)))


class TestCurriculum:
    def test_modes_and_factors(self) -> None:
        seen_topo: set[str] = set()
        seen_iaa: set[str] = set()
        seen_mode: set[str] = set()
        seen_n: set[int] = set()
        for mode in ("bulk", "single-cell", "mixed"):
            sampler = SyntheticCurriculum(mode=mode, seed=11, curriculum=False)
            for _ in range(24):
                ex = sampler.sample()
                seen_topo.add(ex.topology)
                seen_iaa.add(ex.iaa)
                seen_mode.add(ex.mode)
                seen_n.add(ex.n_nodes)
                assert ex.X.shape[1] == ex.n_nodes
                assert ex.y.shape == ex.X.shape
                assert ex.A.shape == (ex.n_nodes, ex.n_nodes)
                if mode != "mixed":
                    assert ex.mode == mode
        assert seen_topo == set(TOPOLOGIES)
        assert seen_iaa == set(IAA_LEVELS)
        assert seen_n <= {10, 50, 100}
        mixed = SyntheticCurriculum(mode="mixed", seed=99, curriculum=False)
        modes = {mixed.sample().mode for _ in range(20)}
        assert modes == {"bulk", "single-cell"}

    def test_snr_sampling_covers_noisy_regime(self) -> None:
        rng = np.random.default_rng(0)
        vals = np.array([sample_snr_l(rng) for _ in range(400)])
        assert vals.min() >= 0.005 - 1e-12
        assert vals.max() <= 100.0 + 1e-12
        assert np.mean(vals <= 0.1) > 0.4

    def test_training_stream_never_imports_gs_loader(self) -> None:
        import sparselink.mlx_train as train_mod

        source = inspect.getsource(train_mod.SyntheticCurriculum)
        assert "gs_loader" not in source
        assert "GsBenchmarkLoader" not in source
        source_sample = inspect.getsource(train_mod.SyntheticCurriculum.sample)
        assert "gs_loader" not in source_sample

    def test_invalid_mode(self) -> None:
        with pytest.raises(ValueError):
            SyntheticCurriculum(mode="heldout", seed=0)  # type: ignore[arg-type]

    def test_sample_retries_transient_generate_grn_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = {"n": 0}

        def flaky_generate(
            n_nodes: int,
            topology: str = "random",
            sparsity: float = 0.2,
            iaa: str = "low",
            seed: int | None = None,
            **kwargs: object,
        ) -> np.ndarray:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("high-IAA stabilization failed")
            return generate_grn(
                n_nodes,
                topology=topology,
                sparsity=sparsity,
                iaa=iaa,
                seed=seed,
            )

        monkeypatch.setattr("sparselink.mlx_train.generate_grn", flaky_generate)
        sampler = SyntheticCurriculum(mode="bulk", seed=3, curriculum=False)
        example = sampler.sample()
        assert calls["n"] >= 2
        assert example.A.shape == (example.n_nodes, example.n_nodes)
        assert np.all(np.isfinite(example.A))
        assert np.all(np.isfinite(example.X))
        assert sampler.step == 1

    def test_sample_raises_after_bounded_retries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def always_fail(
            n_nodes: int,
            topology: str = "random",
            sparsity: float = 0.2,
            iaa: str = "low",
            seed: int | None = None,
            **kwargs: object,
        ) -> np.ndarray:
            raise RuntimeError("high-IAA stabilization failed")

        monkeypatch.setattr("sparselink.mlx_train.generate_grn", always_fail)
        sampler = SyntheticCurriculum(mode="bulk", seed=4, curriculum=False)
        with pytest.raises(RuntimeError, match="20 attempts"):
            sampler.sample()
        assert sampler.step == 0


class TestRegistryAndCli:
    def test_registered(self) -> None:
        assert get_method("neural_grn") is NeuralGRNMethod

    def test_fit_requires_mlx(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(neural_grn_mod, "HAS_MLX", False)
        X, y, _ = _toy_xy()
        with pytest.raises(ImportError, match="sparselink\\[mlx\\]"):
            NeuralGRNMethod(checkpoint="missing").fit(X, y)

    def test_fit_requires_checkpoint(self) -> None:
        if not HAS_MLX:
            pytest.skip("MLX required for checkpoint error path")
        X, y, _ = _toy_xy()
        with pytest.raises(ValueError, match="checkpoint"):
            NeuralGRNMethod().fit(X, y)

    def test_cli_parsers(self) -> None:
        train = build_train_parser().parse_args(
            ["--mode", "bulk", "--steps", "3", "--checkpoint-dir", "tmp_ckpt"]
        )
        assert train.mode == "bulk"
        assert train.steps == 3
        ev = build_eval_parser().parse_args(
            ["--checkpoint", "tmp_ckpt", "--sizes", "N10", "--include-slow"]
        )
        assert ev.checkpoint == "tmp_ckpt"
        assert ev.snr == "SNR10"
        assert ev.include_slow is True

    def test_summary_table(self, tmp_path: Path) -> None:
        from sparselink.mlx_train import write_eval_outputs

        rows = [
            {"method": "lsco", "auroc": 0.7, "aupr": 0.4, "f1": 0.3, "mcc": 0.2},
            {"method": "lsco", "auroc": 0.5, "aupr": 0.2, "f1": 0.1, "mcc": 0.0},
        ]
        text = format_summary_table(rows)
        assert "lsco" in text
        assert "AUROC" in text
        write_eval_outputs(rows, tmp_path / "out.json", tmp_path / "out.md")
        assert (tmp_path / "out.json").exists()
        assert "lsco" in (tmp_path / "out.md").read_text()


@pytest.mark.skipif(not HAS_MLX, reason="MLX is required for neural GRN model tests")
class TestMlxModel:
    def test_forward_shapes_and_diag(self) -> None:
        import mlx.core as mx

        from sparselink.methods.neural_grn import NeuralGRNModel

        X, y, _ = _toy_xy(n=6, seed=4)
        feats = build_grn_features(X, y)
        model = NeuralGRNModel(d_model=16, n_layers=2, n_heads=4)
        logits, weights = model(
            mx.array(feats.pair.astype(np.float32)),
            mx.array(feats.node.astype(np.float32)),
        )
        mx.eval(logits, weights)
        assert tuple(logits.shape) == (6, 6)
        assert tuple(weights.shape) == (6, 6)
        np.testing.assert_allclose(np.array(logits).diagonal(), 0.0, atol=1e-5)
        np.testing.assert_allclose(np.array(weights).diagonal(), 0.0, atol=1e-5)

    def test_model_permutation_equivariance(self) -> None:
        import mlx.core as mx

        from sparselink.methods.neural_grn import NeuralGRNModel

        X, y, _ = _toy_xy(n=6, seed=5)
        feats = build_grn_features(X, y)
        perm = np.array([2, 0, 5, 1, 4, 3])
        model = NeuralGRNModel(d_model=16, n_layers=2, n_heads=4)
        mx.eval(model.parameters())
        logits, weights = model(
            mx.array(feats.pair.astype(np.float32)),
            mx.array(feats.node.astype(np.float32)),
        )
        logits_p, weights_p = model(
            mx.array(feats.pair[np.ix_(perm, perm)].astype(np.float32)),
            mx.array(feats.node[perm].astype(np.float32)),
        )
        mx.eval(logits, weights, logits_p, weights_p)
        np.testing.assert_allclose(
            np.array(logits_p), np.array(logits)[np.ix_(perm, perm)], atol=1e-4
        )
        np.testing.assert_allclose(
            np.array(weights_p), np.array(weights)[np.ix_(perm, perm)], atol=1e-4
        )

    def test_one_step_loss_decreases(self) -> None:
        import mlx.core as mx
        import mlx.optimizers as optim

        from sparselink.methods.neural_grn import NeuralGRNModel
        from sparselink.mlx_train import SyntheticCurriculum, train_one_step

        mx.random.seed(0)
        model = NeuralGRNModel(d_model=16, n_layers=2, n_heads=4)
        mx.eval(model.parameters())
        optimizer = optim.AdamW(learning_rate=1e-3)
        example = SyntheticCurriculum(mode="bulk", seed=1, curriculum=False).sample()
        feats = build_grn_features(example.X, example.y)
        logits, weights = model(
            mx.array(feats.pair.astype(np.float32)),
            mx.array(feats.node.astype(np.float32)),
        )
        mx.eval(logits, weights)
        before = grn_loss_numpy(np.array(logits), np.array(weights), example.A)
        train_one_step(model, optimizer, example)
        logits2, weights2 = model(
            mx.array(feats.pair.astype(np.float32)),
            mx.array(feats.node.astype(np.float32)),
        )
        mx.eval(logits2, weights2)
        after = grn_loss_numpy(np.array(logits2), np.array(weights2), example.A)
        assert after < before

    def test_checkpoint_roundtrip_and_fit(self, tmp_path: Path) -> None:
        import mlx.core as mx

        from sparselink.methods.neural_grn import (
            NeuralGRNModel,
            default_model_config,
            load_neural_grn_checkpoint,
            save_neural_grn_checkpoint,
        )

        X, y, _ = _toy_xy(n=6, seed=6)
        model = NeuralGRNModel(d_model=16, n_layers=2, n_heads=4)
        mx.eval(model.parameters())
        config = default_model_config(d_model=16, n_layers=2, n_heads=4)
        save_neural_grn_checkpoint(model, tmp_path, config, metrics={"step": 0})
        loaded, loaded_cfg = load_neural_grn_checkpoint(tmp_path)
        assert loaded_cfg["d_model"] == 16
        feats = build_grn_features(X, y)
        a = model(
            mx.array(feats.pair.astype(np.float32)),
            mx.array(feats.node.astype(np.float32)),
        )
        b = loaded(
            mx.array(feats.pair.astype(np.float32)),
            mx.array(feats.node.astype(np.float32)),
        )
        mx.eval(*a, *b)
        np.testing.assert_allclose(np.array(a[0]), np.array(b[0]), atol=1e-5)
        result = NeuralGRNMethod(checkpoint=tmp_path).fit(X, y)
        assert result.adjacency_matrix.shape == (6, 6)
        np.testing.assert_allclose(np.diag(result.adjacency_matrix), 0.0)
        assert (tmp_path / "weights.safetensors").exists()
        assert (tmp_path / "config.json").exists()
        assert (tmp_path / "metrics.jsonl").exists()

    def test_short_train_and_heldout_eval(self, tmp_path: Path) -> None:
        from sparselink.mlx_train import evaluate_heldout, train_grn

        ckpt = train_grn(
            mode="bulk",
            steps=2,
            checkpoint_dir=tmp_path / "ckpt",
            seed=0,
            val_every=2,
            d_model=16,
            n_layers=1,
            n_heads=4,
            curriculum=True,
        )
        rows = evaluate_heldout(
            checkpoint=ckpt,
            methods=["neural_grn", "lsco"],
            sizes=["N10"],
            snr="SNR10",
            datasets_root=FIXTURES / "gs-datasets",
            networks_root=FIXTURES / "gs-networks",
            allow_download=False,
            max_datasets=1,
        )
        assert {r["method"] for r in rows} == {"neural_grn", "lsco"}
        assert all(np.isfinite(r["auroc"]) for r in rows)
        assert (ckpt / "weights.safetensors").exists()
        assert (ckpt / "config.json").exists()

    def test_checkpoint_saved_without_validation(self, tmp_path: Path) -> None:
        from sparselink.mlx_train import train_grn

        ckpt = train_grn(
            mode="bulk",
            steps=1,
            checkpoint_dir=tmp_path / "ckpt_noval",
            seed=1,
            val_every=0,
            d_model=16,
            n_layers=1,
            n_heads=4,
            curriculum=False,
        )
        assert (ckpt / "weights.safetensors").exists()
        assert (ckpt / "config.json").exists()

    def test_model_and_checkpoint_errors(self, tmp_path: Path) -> None:
        from sparselink.methods.neural_grn import (
            NeuralGRNModel,
            load_neural_grn_checkpoint,
        )

        with pytest.raises(ValueError, match="divisible"):
            NeuralGRNModel(d_model=15, n_heads=4)
        with pytest.raises(FileNotFoundError):
            load_neural_grn_checkpoint(tmp_path)
        (tmp_path / "config.json").write_text("{}")
        with pytest.raises(FileNotFoundError):
            load_neural_grn_checkpoint(tmp_path)

    def test_cli_mains(self, tmp_path: Path) -> None:
        from sparselink.mlx_train import eval_main, train_main

        ckpt = tmp_path / "cli_ckpt"
        train_main(
            [
                "--mode",
                "bulk",
                "--steps",
                "1",
                "--checkpoint-dir",
                str(ckpt),
                "--d-model",
                "16",
                "--n-layers",
                "1",
                "--val-every",
                "1",
            ]
        )
        eval_main(
            [
                "--checkpoint",
                str(ckpt),
                "--methods",
                "lsco",
                "--sizes",
                "N10",
                "--datasets-root",
                str(FIXTURES / "gs-datasets"),
                "--networks-root",
                str(FIXTURES / "gs-networks"),
                "--max-datasets",
                "1",
                "--json-out",
                str(tmp_path / "eval.json"),
                "--markdown-out",
                str(tmp_path / "eval.md"),
            ]
        )
        assert (ckpt / "weights.safetensors").exists()
        assert (tmp_path / "eval.json").exists()
