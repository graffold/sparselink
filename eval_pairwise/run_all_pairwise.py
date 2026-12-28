"""Evaluate PairwiseGRNModel checkpoints on GeneSPIDER, DREAM4, and BEELINE.

Uses sparselink loaders. Feature set is ``pairwise18`` or ``spike29``.
Requires ``pip install sparselink[mlx]``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from sparselink.avici_grn.ablations.spike_features import (
    compute_spike_pairwise_features,
)
from sparselink.avici_grn.pairwise_features import compute_pairwise_features
from sparselink.avici_grn.pairwise_model import (
    HAS_MLX,
    PairwiseGRNConfig,
    PairwiseGRNModel,
)
from sparselink.bench.beeline import evaluate_beeline, load_beeline_suite
from sparselink.bench.dream4 import load_dream4_suite
from sparselink.bench.gs_loader import GsBenchmarkLoader
from sparselink.bench.metrics import evaluate

LABELS = ("best_combo", "best_auroc")


def _require_mlx() -> Any:
    if not HAS_MLX:
        raise ImportError(
            "eval pairwise requires MLX. Install with: pip install sparselink[mlx]"
        )
    import mlx.core as mx

    return mx


def load_pairwise_checkpoint(directory: str | Path) -> Any:
    mx = _require_mlx()
    ckpt = Path(directory)
    cfg = PairwiseGRNConfig.from_dict(json.loads((ckpt / "config.json").read_text()))
    model = PairwiseGRNModel(cfg)
    weights = mx.load(str(ckpt / "weights.safetensors"))
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    return model


def predict_prob_signed(
    model: Any,
    Y: np.ndarray,
    P: np.ndarray | None,
    *,
    feature_set: str = "pairwise18",
    zero_spike: bool = False,
) -> np.ndarray:
    mx = _require_mlx()
    if feature_set == "spike29":
        E = compute_spike_pairwise_features(Y, P)
        if zero_spike:
            E = E.copy()
            E[:, :, 18:] = 0.0
    else:
        E = compute_pairwise_features(Y, P)
    logits, weights = model(mx.array(E))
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eval-pairwise")
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--out-dir", default="eval_pairwise")
    parser.add_argument("--dream4-root", default=None)
    parser.add_argument("--beeline-root", default=None)
    parser.add_argument("--max-cells", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--datasets-root", default=None)
    parser.add_argument("--networks-root", default=None)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--sizes", nargs="+", default=["N10", "N50", "N100"])
    parser.add_argument(
        "--feature-set", choices=["pairwise18", "spike29"], default="pairwise18"
    )
    parser.add_argument("--zero-spike", action="store_true")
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
    models = {label: load_pairwise_checkpoint(ckpt_root / label) for label in LABELS}
    if args.suite in {"dream4", "all"}:
        if not args.dream4_root:
            raise SystemExit("DREAM4 evaluation requires --dream4-root")
        items = load_dream4_suite(args.dream4_root)
        path = out_dir / "dream4_pairwise.jsonl"
        with path.open("w") as handle:
            for ds in items:
                for label, model in models.items():
                    configs = [(False, f"{label}_no_p")]
                    if np.any(np.abs(ds.P) > 0):
                        configs.append((True, f"{label}_with_p"))
                    for use_p, method in configs:
                        t0 = time.perf_counter()
                        row: dict[str, Any] = {
                            "dataset": ds.name,
                            "checkpoint": label,
                            "method": method,
                            "has_P": use_p,
                        }
                        try:
                            pred = predict_prob_signed(
                                model,
                                ds.Y,
                                ds.P if use_p else None,
                                feature_set=args.feature_set,
                                zero_spike=args.zero_spike,
                            )
                            metrics = evaluate(ds.A, pred)
                            row.update(
                                auroc=metrics.auroc,
                                aupr=metrics.aupr,
                                error=None,
                            )
                        except Exception as exc:
                            row.update(
                                auroc=None,
                                aupr=None,
                                error=f"{type(exc).__name__}: {str(exc)[:200]}",
                            )
                        row["seconds"] = round(time.perf_counter() - t0, 3)
                        _write_row(handle, row)
    if args.suite in {"beeline", "all"}:
        if not args.beeline_root:
            raise SystemExit("BEELINE evaluation requires --beeline-root")
        items_b = load_beeline_suite(
            args.beeline_root, max_cells=args.max_cells, seed=args.seed
        )
        path = out_dir / "beeline_pairwise.jsonl"
        with path.open("w") as handle:
            for bds in items_b:
                for label, model in models.items():
                    t0 = time.perf_counter()
                    brow: dict[str, Any] = {
                        "dataset": bds.name,
                        "checkpoint": label,
                        "has_P": False,
                    }
                    try:
                        pred = predict_prob_signed(
                            model,
                            bds.Y,
                            None,
                            feature_set=args.feature_set,
                            zero_spike=args.zero_spike,
                        )
                        bmetrics = evaluate_beeline(bds.A, pred)
                        brow.update(
                            auroc=bmetrics.auroc,
                            aupr=bmetrics.aupr,
                            aupr_ratio=bmetrics.aupr_ratio,
                            error=None,
                        )
                    except Exception as exc:
                        brow.update(
                            auroc=None,
                            aupr=None,
                            aupr_ratio=None,
                            error=f"{type(exc).__name__}: {str(exc)[:200]}",
                        )
                    brow["seconds"] = round(time.perf_counter() - t0, 3)
                    _write_row(handle, brow)
    if args.suite in {"genespider", "all"}:
        loader = GsBenchmarkLoader(
            datasets_root=args.datasets_root,
            networks_root=args.networks_root,
            allow_download=args.allow_download,
        )
        for size in args.sizes:
            datasets = loader.load_datasets(size=size, snr="SNR10")
            networks = {net.name: net for net in loader.load_networks(size=size)}
            for use_p, tag in ((True, "with_p"), (False, "no_p")):
                for label, model in models.items():
                    path = out_dir / f"gs_{tag}_{size}_{label}.jsonl"
                    with path.open("w") as handle:
                        for gds in datasets:
                            low = gds.name.lower()
                            if "counts" in low or "log1p" in low:
                                continue
                            net = networks.get(gds.network_name)
                            if net is None:
                                continue
                            t0 = time.perf_counter()
                            grow: dict[str, Any] = {
                                "dataset": gds.name,
                                "size": size,
                                "checkpoint": label,
                                "has_P": use_p,
                            }
                            try:
                                pred = predict_prob_signed(
                                    model,
                                    gds.Y,
                                    gds.P if use_p else None,
                                    feature_set=args.feature_set,
                                    zero_spike=args.zero_spike,
                                )
                                metrics = evaluate(net.A, pred)
                                grow.update(
                                    auroc=metrics.auroc,
                                    aupr=metrics.aupr,
                                    error=None,
                                )
                            except Exception as exc:
                                grow.update(
                                    auroc=None,
                                    aupr=None,
                                    error=f"{type(exc).__name__}: {str(exc)[:200]}",
                                )
                            grow["seconds"] = round(time.perf_counter() - t0, 3)
                            _write_row(handle, grow)


if __name__ == "__main__":
    main()
