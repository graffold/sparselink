"""BEELINE curated single-cell dataset loaders and evaluation helpers.

``ExpressionData.csv`` is genes x cells. ``refNetwork.csv`` stores
``Gene1`` (regulator) -> ``Gene2`` (target), converted to
``A[target, regulator]``. Evaluation is directed and off-diagonal.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from sparselink.bench.metrics import MetricsResult, evaluate

__all__ = [
    "BeelineDataset",
    "BeelineMetrics",
    "parse_expression_csv",
    "parse_ref_network",
    "subsample_cells",
    "load_beeline_dataset",
    "discover_beeline_datasets",
    "load_beeline_suite",
    "evaluate_beeline",
]


@dataclass
class BeelineDataset:
    """One BEELINE expression matrix and directed reference network."""

    name: str
    gene_names: list[str]
    A: npt.NDArray[np.floating]
    Y: npt.NDArray[np.floating]
    path: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BeelineMetrics:
    """Directed BEELINE metrics including the standard AUPR ratio."""

    auroc: float
    aupr: float
    aupr_ratio: float
    random_baseline: float
    f1: float
    mcc: float
    metrics: MetricsResult


def _strip_cell(value: str) -> str:
    return value.strip().strip('"').strip("'")


def parse_expression_csv(
    path: str | Path,
) -> tuple[list[str], npt.NDArray[np.floating]]:
    """Parse BEELINE ``ExpressionData.csv`` as genes x cells."""
    path = Path(path)
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 2:
        raise ValueError(f"{path} must contain a header and at least one gene")
    header = [_strip_cell(c) for c in rows[0]]
    # First column is gene names (sometimes unlabeled).
    gene_names: list[str] = []
    data: list[list[float]] = []
    for row in rows[1:]:
        if not row or not any(_strip_cell(c) for c in row):
            continue
        gene = _strip_cell(row[0])
        values = [_strip_cell(c) for c in row[1:]]
        expected = len(header) - 1 if header else len(values)
        if expected <= 0:
            expected = len(values)
        if len(values) != expected:
            raise ValueError(
                f"{path} gene {gene!r} has {len(values)} cells, expected {expected}"
            )
        try:
            data.append([float(v) for v in values])
        except ValueError as exc:
            raise ValueError(f"{path} contains non-numeric expression values") from exc
        gene_names.append(gene)
    if not gene_names:
        raise ValueError(f"{path} has no gene rows")
    Y = np.asarray(data, dtype=np.float64)
    return gene_names, Y


def parse_ref_network(
    path: str | Path,
    gene_names: list[str],
) -> npt.NDArray[np.floating]:
    """Parse ``refNetwork.csv`` (``Gene1`` regulator -> ``Gene2`` target)."""
    path = Path(path)
    with path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"{path} is empty")
    header = [_strip_cell(c).lower() for c in rows[0]]
    start = 0
    i_reg, i_tgt = 0, 1
    if header and (
        header[0] in {"gene1", "regulator", "source", "from"}
        or (len(header) > 1 and header[1] in {"gene2", "target", "to"})
    ):
        start = 1
        if "gene1" in header:
            i_reg = header.index("gene1")
        elif "regulator" in header:
            i_reg = header.index("regulator")
        if "gene2" in header:
            i_tgt = header.index("gene2")
        elif "target" in header:
            i_tgt = header.index("target")
    index = {g: i for i, g in enumerate(gene_names)}
    n = len(gene_names)
    A = np.zeros((n, n), dtype=np.float64)
    for row in rows[start:]:
        if len(row) <= max(i_reg, i_tgt):
            continue
        regulator = _strip_cell(row[i_reg])
        target = _strip_cell(row[i_tgt])
        if regulator not in index or target not in index:
            continue
        if regulator == target:
            continue
        A[index[target], index[regulator]] = 1.0
    np.fill_diagonal(A, 0.0)
    return A


def subsample_cells(
    Y: npt.NDArray[np.floating],
    max_cells: int | None,
    seed: int = 0,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.int64]]:
    """Deterministically subsample cells (columns). Returns Y and kept indices."""
    Y_arr = np.asarray(Y, dtype=np.float64)
    n_cells = int(Y_arr.shape[1])
    if max_cells is None or max_cells >= n_cells:
        idx = np.arange(n_cells, dtype=np.int64)
        return Y_arr, idx
    if max_cells <= 0:
        raise ValueError("max_cells must be positive")
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(n_cells, size=int(max_cells), replace=False))
    return Y_arr[:, chosen], chosen.astype(np.int64)


def load_beeline_dataset(
    directory: str | Path,
    *,
    max_cells: int | None = None,
    seed: int = 0,
    expression_name: str = "ExpressionData.csv",
    network_name: str = "refNetwork.csv",
) -> BeelineDataset:
    """Load one BEELINE dataset directory."""
    directory = Path(directory)
    expr_path = directory / expression_name
    net_path = directory / network_name
    if not expr_path.exists():
        raise FileNotFoundError(f"missing {expr_path}")
    if not net_path.exists():
        raise FileNotFoundError(f"missing {net_path}")
    gene_names, Y = parse_expression_csv(expr_path)
    Y, kept = subsample_cells(Y, max_cells=max_cells, seed=seed)
    A = parse_ref_network(net_path, gene_names)
    return BeelineDataset(
        name=directory.name,
        gene_names=gene_names,
        A=A,
        Y=Y,
        path=str(directory),
        metadata={
            "n_genes": len(gene_names),
            "n_cells": int(Y.shape[1]),
            "subsample_seed": seed,
            "max_cells": max_cells,
            "kept_cells": kept.tolist(),
        },
    )


def discover_beeline_datasets(root: str | Path) -> list[Path]:
    """Find directories that contain ``ExpressionData.csv`` and ``refNetwork.csv``."""
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"BEELINE root not found: {root_path}")
    found: list[Path] = []
    if (root_path / "ExpressionData.csv").exists() and (
        root_path / "refNetwork.csv"
    ).exists():
        found.append(root_path)
    for expr in sorted(root_path.rglob("ExpressionData.csv")):
        directory = expr.parent
        if directory == root_path:
            continue
        if (directory / "refNetwork.csv").exists():
            found.append(directory)
    # Preserve order, drop duplicates.
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in found:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def load_beeline_suite(
    root: str | Path,
    *,
    max_cells: int | None = None,
    seed: int = 0,
) -> list[BeelineDataset]:
    """Load every discovered BEELINE dataset under ``root``."""
    dirs = discover_beeline_datasets(root)
    if not dirs:
        raise FileNotFoundError(f"no BEELINE datasets under {root}")
    return [load_beeline_dataset(d, max_cells=max_cells, seed=seed) for d in dirs]


def evaluate_beeline(
    true_network: npt.NDArray[np.floating],
    predicted: npt.NDArray[np.floating],
) -> BeelineMetrics:
    """Directed off-diagonal evaluation with BEELINE AUPR ratio.

    The random AUPR baseline is the density of true off-diagonal edges.
    """
    metrics = evaluate(true_network, predicted)
    n = true_network.shape[0]
    mask = ~np.eye(n, dtype=bool)
    y_true = true_network[mask] != 0
    n_off = int(mask.sum())
    baseline = float(np.mean(y_true)) if n_off else 0.0
    ratio = float(metrics.aupr / baseline) if baseline > 0 else 0.0
    return BeelineMetrics(
        auroc=metrics.auroc,
        aupr=metrics.aupr,
        aupr_ratio=ratio,
        random_baseline=baseline,
        f1=metrics.f1,
        mcc=metrics.mcc,
        metrics=metrics,
    )
