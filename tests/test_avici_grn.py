"""Offline tests for avici_grn features, data stream, registry, and MLX paths."""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pytest

import sparselink.methods  # noqa: F401
from sparselink import get_method
from sparselink.avici_grn.config import AviciGRNConfig
from sparselink.avici_grn.data import (
    REGIMES,
    AsyncSyntheticStream,
    generate_one_example,
)
from sparselink.avici_grn.features import FEATURE_DIM, build_raw_matrix_features
from sparselink.avici_grn.model import HAS_MLX
from sparselink.avici_grn.train import build_train_parser, cosine_lr
from sparselink.methods import avici_grn as avici_method_mod
from sparselink.methods.avici_grn import AviciGRNMethod, score_edges


class TestRawMatrixFeatures:
    def test_shapes_dtype_and_finite(self) -> None:
        rng = np.random.default_rng(0)
        Y = rng.normal(size=(6, 10))
        P = np.zeros((6, 10))
        P[0, 0] = -1.0
        feats = build_raw_matrix_features(Y, P)
        assert feats.shape == (6, 10, FEATURE_DIM)
        assert feats.dtype == np.float32
        assert np.isfinite(feats).all()
        assert FEATURE_DIM == 11

    def test_sanitization_extreme_counts_nan_inf(self) -> None:
        Y = np.array(
            [[0.0, 1e94, np.nan, np.inf], [-np.inf, 0.0, 500.0, 1.0]],
            dtype=np.float64,
        )
        P = np.array([[1.0, 0.0, np.nan, 0.0], [0.0, -1.0, 0.0, 0.0]], dtype=np.float64)
        feats = build_raw_matrix_features(Y, P)
        assert feats.shape == (2, 4, 11)
        assert feats.dtype == np.float32
        assert np.all(np.isfinite(feats))

    def test_p_none_vs_p_provided(self) -> None:
        rng = np.random.default_rng(1)
        Y = rng.normal(size=(5, 8))
        none_feats = build_raw_matrix_features(Y, None)
        zeros = build_raw_matrix_features(Y, np.zeros((5, 8)))
        P = np.zeros((5, 8))
        P[1, 2] = -1.0
        with_p = build_raw_matrix_features(Y, P)
        assert none_feats.shape == with_p.shape
        np.testing.assert_allclose(none_feats[..., 8], 0.0)
        np.testing.assert_allclose(zeros[..., 8], 0.0)
        np.testing.assert_allclose(with_p[..., 8], 1.0)
        assert with_p[1, 2, 5] == pytest.approx(-1.0)
        assert with_p[1, 2, 7] == pytest.approx(1.0)
        np.testing.assert_allclose(none_feats[..., 5:8], 0.0)

    def test_count_regime_channel(self) -> None:
        Y = np.array([[0.0, 80.0, 3.0], [1.0, 2.0, 0.0]])
        feats = build_raw_matrix_features(Y, None)
        np.testing.assert_allclose(feats[..., 4], 1.0)
        Y_signed = np.array([[-1.0, 80.0], [0.5, 0.0]])
        feats_signed = build_raw_matrix_features(Y_signed, None)
        np.testing.assert_allclose(feats_signed[..., 4], 0.0)

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="2D"):
            build_raw_matrix_features(np.ones(4))
        with pytest.raises(ValueError, match="does not match"):
            build_raw_matrix_features(np.ones((3, 4)), np.ones((3, 3)))


class TestSyntheticStream:
    def test_generate_one_example_regimes(self) -> None:
        rng = np.random.default_rng(2)
        for regime in REGIMES:
            ex = generate_one_example(
                rng, n_nodes=10, regime=regime, replicates=2, snr=0.1
            )
            assert ex.A.shape == (10, 10)
            assert ex.feats.shape[0] == 10
            assert ex.feats.shape[2] == FEATURE_DIM
            assert np.isfinite(ex.feats).all()
            assert ex.regime == regime

    def test_unspecified_size_uses_sampler(self) -> None:
        rng = np.random.default_rng(11)
        ex = generate_one_example(rng, regime="bulk", topology="random", iaa="low")
        assert ex.n_nodes in {10, 15, 20, 30, 50, 75, 100}
        assert ex.feats.shape[0] == ex.n_nodes

    def test_training_stream_never_imports_gs_loader(self) -> None:
        import sparselink.avici_grn.data as data_mod

        source = inspect.getsource(data_mod)
        assert "gs_loader" not in source
        assert "GsBenchmarkLoader" not in source

    def test_async_stream_one_example(self) -> None:
        stream = AsyncSyntheticStream(seed=3, num_workers=1, queue_size=2)
        try:
            ex = stream.next()
            assert ex.feats.ndim == 3
            assert np.isfinite(ex.A).all()
        finally:
            stream.close()

    def test_generate_retries_then_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def always_fail(*args: object, **kwargs: object) -> np.ndarray:
            raise RuntimeError("unstable")

        monkeypatch.setattr("sparselink.avici_grn.data.generate_grn", always_fail)
        with pytest.raises(RuntimeError, match="25 attempts"):
            generate_one_example(np.random.default_rng(0), n_nodes=10, regime="bulk")


class TestConfigAndScoring:
    def test_config_roundtrip_ignores_extra_keys(self) -> None:
        cfg = AviciGRNConfig(d_model=32, n_heads=4, n_layers=1, d_ff=64)
        payload = cfg.to_dict()
        payload["unused"] = 1
        loaded = AviciGRNConfig.from_dict(payload)
        assert loaded.d_model == 32
        assert loaded.in_dim == FEATURE_DIM

    def test_score_modes(self) -> None:
        logits = np.array([[0.0, 2.0], [-2.0, 0.0]])
        weights = np.array([[0.0, -0.4], [0.8, 0.0]])
        signed = score_edges(logits, weights, mode="prob_signed")
        raw = score_edges(logits, weights, mode="signed_score")
        assert signed[0, 1] < 0
        assert raw[0, 1] < 0
        np.testing.assert_allclose(np.diag(signed), 0.0)
        with pytest.raises(ValueError, match="score"):
            score_edges(logits, weights, mode="nope")  # type: ignore[arg-type]

    def test_cosine_lr_warmup_and_decay(self) -> None:
        warm = cosine_lr(0, 100, 3e-4, 1e-5, 10)
        later = cosine_lr(50, 100, 3e-4, 1e-5, 10)
        assert warm < 3e-4
        assert later < 3e-4


class TestRegistryAndCli:
    def test_registered(self) -> None:
        assert get_method("avici_grn") is AviciGRNMethod

    def test_fit_requires_mlx(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(avici_method_mod, "HAS_MLX", False)
        X = np.random.default_rng(0).normal(size=(8, 4))
        with pytest.raises(ImportError, match="sparselink\\[mlx\\]"):
            AviciGRNMethod(checkpoint="missing").fit(X)

    def test_fit_requires_checkpoint(self) -> None:
        if not HAS_MLX:
            pytest.skip("MLX required for checkpoint error path")
        X = np.random.default_rng(0).normal(size=(8, 4))
        with pytest.raises(ValueError, match="checkpoint"):
            AviciGRNMethod().fit(X)

    def test_cli_parser(self) -> None:
        args = build_train_parser().parse_args(
            ["--out-dir", "tmp_ckpt", "--steps", "3", "--dtype", "float32"]
        )
        assert args.out_dir == "tmp_ckpt"
        assert args.steps == 3
        args2 = build_train_parser().parse_args(["--checkpoint-dir", "alt"])
        assert args2.out_dir == "alt"
        assert args2.data_mix == "v1"

    def test_placeholder_model_without_mlx(self) -> None:
        if HAS_MLX:
            pytest.skip("placeholder only used without MLX")
        from sparselink.avici_grn.checkpoint import (
            load_avici_grn_checkpoint,
            save_avici_grn_checkpoint,
        )
        from sparselink.avici_grn.losses import avici_grn_loss
        from sparselink.avici_grn.model import AviciGRNModel, count_parameters
        from sparselink.avici_grn.train import train_main

        with pytest.raises(ImportError, match="sparselink\\[mlx\\]"):
            AviciGRNModel()
        with pytest.raises(ImportError, match="sparselink\\[mlx\\]"):
            count_parameters(object())
        with pytest.raises(ImportError, match="sparselink\\[mlx\\]"):
            avici_grn_loss(np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)))
        with pytest.raises(ImportError, match="sparselink\\[mlx\\]"):
            load_avici_grn_checkpoint("missing")
        with pytest.raises(ImportError, match="sparselink\\[mlx\\]"):
            save_avici_grn_checkpoint(object(), "missing")
        with pytest.raises(ImportError, match="sparselink\\[mlx\\]"):
            train_main(["--out-dir", "tmp", "--steps", "1"])


@pytest.mark.skipif(not HAS_MLX, reason="MLX is required for avici_grn model tests")
class TestMlxAviciModel:
    def _tiny_config(self) -> AviciGRNConfig:
        return AviciGRNConfig(
            d_model=32,
            n_heads=4,
            d_ff=64,
            n_layers=1,
            d_pair_embed=16,
            n_pair_heads=2,
            d_pair_head=8,
            d_pair_hidden=16,
            n_pair_layers=1,
            n_pair_attn_heads=4,
            compute_dtype="float32",
        )

    def test_forward_shapes_and_diag(self) -> None:
        import mlx.core as mx

        from sparselink.avici_grn.model import AviciGRNModel

        rng = np.random.default_rng(4)
        Y = rng.normal(size=(6, 9))
        feats = build_raw_matrix_features(Y, None)
        model = AviciGRNModel(self._tiny_config())
        logits, weights = model(mx.array(feats))
        mx.eval(logits, weights)
        assert tuple(logits.shape) == (6, 6)
        assert tuple(weights.shape) == (6, 6)
        np.testing.assert_allclose(np.array(logits).diagonal(), 0.0, atol=1e-5)
        np.testing.assert_allclose(np.array(weights).diagonal(), 0.0, atol=1e-5)

    def test_checkpoint_roundtrip_and_fit(self, tmp_path: Path) -> None:
        import mlx.core as mx

        from sparselink.avici_grn.checkpoint import (
            load_avici_grn_checkpoint,
            save_avici_grn_checkpoint,
        )
        from sparselink.avici_grn.model import AviciGRNModel

        rng = np.random.default_rng(5)
        X = rng.normal(size=(9, 6))
        y = np.zeros_like(X)
        y[:, 0] = -1.0
        config = self._tiny_config()
        model = AviciGRNModel(config)
        mx.eval(model.parameters())
        save_avici_grn_checkpoint(model, tmp_path / "best_auroc", config, {"step": 1})
        loaded, loaded_cfg = load_avici_grn_checkpoint(tmp_path / "best_auroc")
        assert loaded_cfg.d_model == 32
        feats = build_raw_matrix_features(X.T, y.T)
        a = model(mx.array(feats))
        b = loaded(mx.array(feats))
        mx.eval(*a, *b)
        np.testing.assert_allclose(np.array(a[0]), np.array(b[0]), atol=1e-5)

        result = AviciGRNMethod(checkpoint=tmp_path / "best_auroc").fit(X, y)
        assert result.adjacency_matrix.shape == (6, 6)
        np.testing.assert_allclose(np.diag(result.adjacency_matrix), 0.0)
        assert "prob_signed" in result.metadata
        assert "signed_score" in result.metadata
        result_obs = AviciGRNMethod(checkpoint=tmp_path / "best_auroc").fit(X)
        assert result_obs.metadata["has_P"] is False
        result_signed = AviciGRNMethod(
            checkpoint=tmp_path / "best_auroc", score="signed_score"
        ).fit(X, y)
        assert result_signed.adjacency_matrix.shape == (6, 6)
        assert (tmp_path / "best_auroc" / "weights.safetensors").exists()
        assert (tmp_path / "best_auroc" / "config.json").exists()

    def test_loss_and_one_step(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim

        from sparselink.avici_grn.losses import avici_grn_loss
        from sparselink.avici_grn.model import AviciGRNModel

        rng = np.random.default_rng(6)
        ex = generate_one_example(rng, n_nodes=10, regime="bulk", replicates=2, snr=0.1)
        model = AviciGRNModel(self._tiny_config())
        mx.eval(model.parameters())
        x = mx.array(ex.feats)
        A = mx.array(ex.A)

        def loss_fn(mdl: object) -> object:
            logits, weights = mdl(x)  # type: ignore[operator]
            total, _ = avici_grn_loss(logits, weights, A)
            return total

        logits, weights = model(x)
        total, parts = avici_grn_loss(logits, weights, A)
        mx.eval(total, parts["focal"])
        assert np.isfinite(float(total.item()))
        before = float(total.item())
        vg = nn.value_and_grad(model, loss_fn)
        opt = optim.AdamW(learning_rate=1e-3)
        loss, grads = vg(model)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        logits2, weights2 = model(x)
        total2, _ = avici_grn_loss(logits2, weights2, A)
        mx.eval(total2)
        assert float(total2.item()) <= before + 1e-3

    def test_checkpoint_errors(self, tmp_path: Path) -> None:
        from sparselink.avici_grn.checkpoint import load_avici_grn_checkpoint

        with pytest.raises(FileNotFoundError):
            load_avici_grn_checkpoint(tmp_path)
        (tmp_path / "config.json").write_text("{}")
        with pytest.raises(FileNotFoundError):
            load_avici_grn_checkpoint(tmp_path)

    def test_short_train(self, tmp_path: Path) -> None:
        from sparselink.avici_grn.data import generate_one_example as gen
        from sparselink.avici_grn.train import train_avici_grn

        rng = np.random.default_rng(7)
        val = [
            gen(
                rng,
                n_nodes=10,
                regime="bulk",
                topology="random",
                snr=0.01,
                replicates=2,
            )
        ]
        out = train_avici_grn(
            out_dir=tmp_path / "run",
            steps=1,
            grad_accum=1,
            val_every=1,
            log_every=1,
            dtype="float32",
            d_model=32,
            n_layers=1,
            n_heads=4,
            d_ff=64,
            seed=0,
            num_workers=1,
            val_examples=val,
        )
        assert (out / "best_auroc" / "weights.safetensors").exists()
        assert (out / "best_combo" / "config.json").exists()
        assert (out / "latest" / "weights.safetensors").exists()
