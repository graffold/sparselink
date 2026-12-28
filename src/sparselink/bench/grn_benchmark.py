"""Benchmark runner for DREAM4 and BEELINE GRN suites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

import sparselink.methods  # noqa: F401
from sparselink.bench.beeline import evaluate_beeline, load_beeline_suite
from sparselink.bench.dream4 import load_dream4_suite
from sparselink.bench.metrics import evaluate
from sparselink.bench.runner import PERTURBATION_AWARE_METHODS
from sparselink.registry import get_method

CHECKPOINT_METHODS = frozenset({"neural_grn", "avici_grn"})

__all__ = [
    "CHECKPOINT_METHODS",
    "fit_method",
    "run_dream4_benchmark",
    "run_beeline_benchmark",
    "build_parser",
    "main",
]


def fit_method(
    method_name: str,
    Y: np.ndarray,
    P: np.ndarray | None,
    *,
    use_p: bool,
    checkpoint: str | Path | None = None,
) -> np.ndarray:
    """Fit a registered method on genes x samples data.

    ``Y`` and optional ``P`` are genes x samples. Methods receive
    ``X = Y.T`` and, when ``use_p`` is True, ``y = P.T``.
    """
    cls = get_method(method_name)
    if method_name in CHECKPOINT_METHODS:
        method = cls(checkpoint=checkpoint)
    else:
        method = cls()
    X = np.asarray(Y, dtype=float).T
    wants_p = use_p and (
        method_name in PERTURBATION_AWARE_METHODS or method_name in CHECKPOINT_METHODS
    )
    if wants_p and P is not None:
        result = method.fit(X, np.asarray(P, dtype=float).T)
    else:
        result = method.fit(X)
    return np.asarray(result.adjacency_matrix, dtype=float)


def _p_modes(ablate_p: bool) -> list[bool]:
    if ablate_p:
        return [True, False]
    return [True]


def run_dream4_benchmark(
    root: str | Path,
    methods: list[str],
    *,
    size: int | None = None,
    ablate_p: bool = True,
    checkpoint: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Evaluate methods on DREAM4 networks, optionally with and without P."""
    datasets = load_dream4_suite(root, size=size)
    rows: list[dict[str, Any]] = []
    for ds in datasets:
        for use_p in _p_modes(ablate_p):
            for method_name in methods:
                pred = fit_method(
                    method_name,
                    ds.Y,
                    ds.P,
                    use_p=use_p,
                    checkpoint=checkpoint,
                )
                metrics = evaluate(ds.A, pred)
                rows.append(
                    {
                        "suite": "dream4",
                        "dataset": ds.name,
                        "size": ds.size,
                        "method": method_name,
                        "use_p": use_p,
                        "auroc": metrics.auroc,
                        "aupr": metrics.aupr,
                        "f1": metrics.f1,
                        "mcc": metrics.mcc,
                    }
                )
    return rows


def run_beeline_benchmark(
    root: str | Path,
    methods: list[str],
    *,
    max_cells: int | None = None,
    seed: int = 0,
    ablate_p: bool = True,
    checkpoint: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Evaluate methods on BEELINE datasets with directed AUPR ratio."""
    datasets = load_beeline_suite(root, max_cells=max_cells, seed=seed)
    rows: list[dict[str, Any]] = []
    for ds in datasets:
        for use_p in _p_modes(ablate_p):
            for method_name in methods:
                pred = fit_method(
                    method_name,
                    ds.Y,
                    None,
                    use_p=use_p,
                    checkpoint=checkpoint,
                )
                metrics = evaluate_beeline(ds.A, pred)
                rows.append(
                    {
                        "suite": "beeline",
                        "dataset": ds.name,
                        "method": method_name,
                        "use_p": use_p,
                        "auroc": metrics.auroc,
                        "aupr": metrics.aupr,
                        "aupr_ratio": metrics.aupr_ratio,
                        "random_baseline": metrics.random_baseline,
                        "f1": metrics.f1,
                        "mcc": metrics.mcc,
                    }
                )
    return rows


def format_rows(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "(no results)"
    header = (
        f"{'suite':<8} {'dataset':<22} {'method':<14} {'P':>3} "
        f"{'AUROC':>7} {'AUPR':>7} {'AUPR_R':>7} {'F1':>7} {'MCC':>7}"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        ratio = row.get("aupr_ratio")
        ratio_s = f"{ratio:7.3f}" if isinstance(ratio, float) else f"{'':>7}"
        lines.append(
            f"{row['suite']:<8} {str(row['dataset'])[:22]:<22} {row['method']:<14} "
            f"{'yes' if row['use_p'] else 'no':>3} "
            f"{row['auroc']:7.3f} {row['aupr']:7.3f} {ratio_s} "
            f"{row['f1']:7.3f} {row['mcc']:7.3f}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench-grn",
        description="Evaluate sparselink methods on DREAM4 and/or BEELINE.",
    )
    parser.add_argument(
        "--suite",
        choices=["dream4", "beeline", "both"],
        default="both",
    )
    parser.add_argument("--dream4-root", default=None)
    parser.add_argument("--beeline-root", default=None)
    parser.add_argument("--dream4-size", type=int, default=None, choices=[10, 100])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["lsco", "lasso", "elastic_net"],
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--max-cells", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no-ablate-p",
        action="store_true",
        help="Evaluate with P only (skip the P=None ablation).",
    )
    parser.add_argument("--json-out", default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    rows: list[dict[str, Any]] = []
    ablate_p = not args.no_ablate_p
    if args.suite in {"dream4", "both"}:
        if not args.dream4_root:
            raise SystemExit("bench-grn --suite dream4 requires --dream4-root")
        rows.extend(
            run_dream4_benchmark(
                args.dream4_root,
                list(args.methods),
                size=args.dream4_size,
                ablate_p=ablate_p,
                checkpoint=args.checkpoint,
            )
        )
    if args.suite in {"beeline", "both"}:
        if not args.beeline_root:
            raise SystemExit("bench-grn --suite beeline requires --beeline-root")
        rows.extend(
            run_beeline_benchmark(
                args.beeline_root,
                list(args.methods),
                max_cells=args.max_cells,
                seed=args.seed,
                ablate_p=ablate_p,
                checkpoint=args.checkpoint,
            )
        )
    print(format_rows(rows))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
