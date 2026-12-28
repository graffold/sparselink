"""Evaluate avici_grn_v3 checkpoints on GeneSPIDER, DREAM4, and BEELINE.

Uses sparselink loaders and the ``prob_signed`` score
``sigmoid(edge_logits) * sign(signed_weights)``. Orientation is
``A[target, regulator]``. Requires ``pip install sparselink[mlx]``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from sparselink.avici_grn.ablations.qnorm_features import build_qnorm_matrix_features
from sparselink.avici_grn.checkpoint import load_avici_grn_checkpoint
from sparselink.avici_grn.features import build_raw_matrix_features
from sparselink.avici_grn.model import HAS_MLX
from sparselink.bench.beeline import evaluate_beeline, load_beeline_suite
from sparselink.bench.dream4 import load_dream4_suite
from sparselink.bench.gs_loader import GsBenchmarkLoader
from sparselink.bench.metrics import evaluate

LABELS = ("best_combo", "best_auroc")


def _require_mlx() -> Any:
    if not HAS_MLX:
        raise ImportError(
            "eval avici_grn_v3 requires MLX. Install with: pip install sparselink[mlx]"
        )
    import mlx.core as mx

    return mx


def predict_prob_signed(
    model: Any,
    Y: np.ndarray,
    P: np.ndarray | None,
    *,
    feature_transform: str = "none",
) -> np.ndarray:
    mx = _require_mlx()
    if feature_transform == "qnorm":
        feats = build_qnorm_matrix_features(Y, P)
    else:
        feats = build_raw_matrix_features(Y, P)
    if P is None:
        assert float(np.max(np.abs(feats[:, :, 5:9]))) == 0.0
    logits, weights = model(mx.array(feats))
    mx.eval(logits, weights)
    logits_np = np.array(logits, dtype=np.float64)
    weights_np = np.array(weights, dtype=np.float64)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0)))
    np.fill_diagonal(probs, 0.0)
    np.fill_diagonal(weights_np, 0.0)
    pred = probs * np.where(weights_np >= 0.0, 1.0, -1.0)
    if not np.all(np.isfinite(pred)):
        raise ValueError("non-finite prediction")
    return np.asarray(pred, dtype=np.float64)


def _write_row(handle: Any, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row) + "\n")


def eval_genespider(
    models: dict[str, Any],
    out_dir: Path,
    *,
    datasets_root: str | None,
    networks_root: str | None,
    allow_download: bool,
    sizes: list[str],
    feature_transform: str,
    sc_variant: str,
) -> None:
    loader = GsBenchmarkLoader(
        datasets_root=datasets_root,
        networks_root=networks_root,
        allow_download=allow_download,
    )
    for size in sizes:
        datasets = loader.load_datasets(size=size, snr="SNR10")
        networks = {net.name: net for net in loader.load_networks(size=size)}
        for use_p, tag in ((True, "with_p"), (False, "no_p")):
            for label, model in models.items():
                path = out_dir / f"gs_{tag}_{size}_{label}.jsonl"
                with path.open("w") as handle:
                    for ds in datasets:
                        low = ds.name.lower()
                        if sc_variant == "logfc" and (
                            "counts" in low or "log1p" in low
                        ):
                            continue
                        net = networks.get(ds.network_name)
                        if net is None:
                            continue
                        t0 = time.perf_counter()
                        row: dict[str, Any] = {
                            "dataset": ds.name,
                            "size": size,
                            "checkpoint": label,
                            "has_P": use_p,
                            "scoring": "prob_signed",
                            "sc_variant": sc_variant,
                        }
                        try:
                            pred = predict_prob_signed(
                                model,
                                ds.Y,
                                ds.P if use_p else None,
                                feature_transform=feature_transform,
                            )
                            metrics = evaluate(net.A, pred)
                            row.update(
                                auroc=metrics.auroc,
                                aupr=metrics.aupr,
                                f1=metrics.f1,
                                mcc=metrics.mcc,
                                error=None,
                            )
                        except Exception as exc:
                            row.update(
                                auroc=None,
                                aupr=None,
                                f1=None,
                                mcc=None,
                                error=f"{type(exc).__name__}: {str(exc)[:200]}",
                            )
                        row["seconds"] = round(time.perf_counter() - t0, 3)
                        _write_row(handle, row)


def eval_dream4(
    models: dict[str, Any],
    out_dir: Path,
    root: str,
    size: int | None,
    feature_transform: str,
) -> None:
    items = load_dream4_suite(root, size=size)
    path = out_dir / "dream4_v3.jsonl"
    with path.open("w") as handle:
        for ds in items:
            for label, model in models.items():
                configs = [(False, f"avici_v3_{label}_no_p")]
                if np.any(np.abs(ds.P) > 0):
                    configs.append((True, f"avici_v3_{label}_with_p"))
                for use_p, method in configs:
                    t0 = time.perf_counter()
                    row: dict[str, Any] = {
                        "dataset": ds.name,
                        "size": ds.size,
                        "checkpoint": label,
                        "method": method,
                        "has_P": use_p,
                    }
                    try:
                        pred = predict_prob_signed(
                            model,
                            ds.Y,
                            ds.P if use_p else None,
                            feature_transform=feature_transform,
                        )
                        metrics = evaluate(ds.A, pred)
                        row.update(
                            auroc=metrics.auroc,
                            aupr=metrics.aupr,
                            f1=metrics.f1,
                            mcc=metrics.mcc,
                            error=None,
                        )
                    except Exception as exc:
                        row.update(
                            auroc=None,
                            aupr=None,
                            f1=None,
                            mcc=None,
                            error=f"{type(exc).__name__}: {str(exc)[:200]}",
                        )
                    row["seconds"] = round(time.perf_counter() - t0, 3)
                    _write_row(handle, row)


def eval_beeline(
    models: dict[str, Any],
    out_dir: Path,
    root: str,
    max_cells: int | None,
    seed: int,
    feature_transform: str,
) -> None:
    items = load_beeline_suite(root, max_cells=max_cells, seed=seed)
    path = out_dir / "beeline_v3.jsonl"
    with path.open("w") as handle:
        for ds in items:
            for label, model in models.items():
                t0 = time.perf_counter()
                row: dict[str, Any] = {
                    "dataset": ds.name,
                    "checkpoint": label,
                    "method": f"avici_v3_{label}_no_p",
                    "has_P": False,
                }
                try:
                    pred = predict_prob_signed(
                        model, ds.Y, None, feature_transform=feature_transform
                    )
                    metrics = evaluate_beeline(ds.A, pred)
                    row.update(
                        auroc=metrics.auroc,
                        aupr=metrics.aupr,
                        aupr_ratio=metrics.aupr_ratio,
                        f1=metrics.f1,
                        mcc=metrics.mcc,
                        error=None,
                    )
                except Exception as exc:
                    row.update(
                        auroc=None,
                        aupr=None,
                        aupr_ratio=None,
                        f1=None,
                        mcc=None,
                        error=f"{type(exc).__name__}: {str(exc)[:200]}",
                    )
                row["seconds"] = round(time.perf_counter() - t0, 3)
                _write_row(handle, row)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval-avici-v3",
        description="Evaluate avici_grn_v3 checkpoints on GeneSPIDER, DREAM4, and BEELINE.",
    )
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--out-dir", default="eval_avici_v3")
    parser.add_argument("--dream4-root", default=None)
    parser.add_argument("--dream4-size", type=int, default=None, choices=[10, 100])
    parser.add_argument("--beeline-root", default=None)
    parser.add_argument("--max-cells", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--datasets-root", default=None)
    parser.add_argument("--networks-root", default=None)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--sizes", nargs="+", default=["N10", "N50", "N100"])
    parser.add_argument(
        "--feature-transform", choices=["none", "qnorm"], default="none"
    )
    parser.add_argument(
        "--sc-variant",
        default="logfc",
        help="GeneSPIDER single-cell variant filter. Default logfc matches the verified table.",
    )
    parser.add_argument(
        "--suite",
        choices=["genespider", "dream4", "beeline", "all"],
        default="all",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    _require_mlx()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = Path(args.checkpoint_root)
    models = {
        label: load_avici_grn_checkpoint(ckpt_root / label)[0] for label in LABELS
    }
    if args.suite in {"genespider", "all"}:
        eval_genespider(
            models,
            out_dir,
            datasets_root=args.datasets_root,
            networks_root=args.networks_root,
            allow_download=args.allow_download,
            sizes=list(args.sizes),
            feature_transform=args.feature_transform,
            sc_variant=args.sc_variant,
        )
    if args.suite in {"dream4", "all"}:
        if not args.dream4_root:
            raise SystemExit("DREAM4 evaluation requires --dream4-root")
        eval_dream4(
            models, out_dir, args.dream4_root, args.dream4_size, args.feature_transform
        )
    if args.suite in {"beeline", "all"}:
        if not args.beeline_root:
            raise SystemExit("BEELINE evaluation requires --beeline-root")
        eval_beeline(
            models,
            out_dir,
            args.beeline_root,
            args.max_cells,
            args.seed,
            args.feature_transform,
        )


if __name__ == "__main__":
    main()
