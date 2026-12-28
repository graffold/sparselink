"""DREAM4 in-silico network challenge loaders.

Parses official TSV files for ``InSilico_Size10`` and ``InSilico_Size100``:

* ``*_goldstandard.tsv`` — ``regulator, target, 0/1``
* ``*_multifactorial.tsv``, ``*_knockouts.tsv``, ``*_knockdowns.tsv``,
  ``*_wildtype.tsv`` — expression tables

Orientation matches GeneSPIDER / sparselink: gold-standard rows are
``regulator -> target``, stored as ``A[target, regulator]``.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

DREAM4_SIZES: tuple[int, ...] = (10, 100)
KNOCKOUT_VALUE = -1.0
KNOCKDOWN_VALUE = -0.5

_GOLD_RE = re.compile(
    r"(?:insilico[_-]?)?size(?P<size>10|100)[_-](?P<idx>\d+).*goldstandard",
    re.IGNORECASE,
)
_FILE_RE = re.compile(
    r"(?:insilico[_-]?)?size(?P<size>10|100)[_-](?P<idx>\d+)[_-](?P<kind>goldstandard|multifactorial|knockouts|knockdowns|wildtype)",
    re.IGNORECASE,
)

__all__ = [
    "DREAM4_SIZES",
    "KNOCKOUT_VALUE",
    "KNOCKDOWN_VALUE",
    "Dream4Dataset",
    "parse_goldstandard",
    "parse_expression_tsv",
    "build_perturbation_matrix",
    "load_dream4_network",
    "discover_dream4_networks",
    "load_dream4_suite",
]


@dataclass
class Dream4Dataset:
    """One DREAM4 in-silico network with stacked expression and perturbations."""

    name: str
    size: int
    index: int
    gene_names: list[str]
    A: npt.NDArray[np.floating]
    Y: npt.NDArray[np.floating]
    P: npt.NDArray[np.floating]
    path: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _read_tsv_rows(path: Path) -> list[list[str]]:
    text = path.read_text()
    dialect = csv.excel_tab
    rows = list(csv.reader(text.splitlines(), dialect=dialect))
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def _strip_cell(value: str) -> str:
    return value.strip().strip('"').strip("'")


def parse_goldstandard(
    path: str | Path,
    gene_names: list[str] | None = None,
) -> tuple[npt.NDArray[np.floating], list[str]]:
    """Parse ``*_goldstandard.tsv`` into ``A[target, regulator]``.

    Each row is ``regulator, target, 0/1``. Self-loops are ignored.
    """
    path = Path(path)
    rows = _read_tsv_rows(path)
    edges: list[tuple[str, str, float]] = []
    names: list[str] = []
    seen: set[str] = set()
    start = 0
    header = [_strip_cell(c).lower() for c in rows[0]]
    if header and header[0] in {"regulator", "gene1", "source", "from"}:
        start = 1
    for row in rows[start:]:
        if len(row) < 3:
            continue
        regulator = _strip_cell(row[0])
        target = _strip_cell(row[1])
        if not regulator or not target:
            continue
        try:
            value = float(_strip_cell(row[2]))
        except ValueError as exc:
            raise ValueError(f"{path} has non-numeric gold-standard value") from exc
        edges.append((regulator, target, value))
        for gene in (regulator, target):
            if gene not in seen:
                seen.add(gene)
                names.append(gene)
    if gene_names is None:
        gene_names = names
    index = {g: i for i, g in enumerate(gene_names)}
    n = len(gene_names)
    A = np.zeros((n, n), dtype=np.float64)
    for regulator, target, value in edges:
        if regulator not in index or target not in index:
            raise KeyError(f"{path} references unknown gene {regulator!r}->{target!r}")
        if regulator == target:
            continue
        # A[i, j] = j -> i  (row = target, column = regulator)
        A[index[target], index[regulator]] = value
    np.fill_diagonal(A, 0.0)
    return A, list(gene_names)


def parse_expression_tsv(
    path: str | Path,
) -> tuple[list[str], npt.NDArray[np.floating]]:
    """Parse a DREAM4 expression TSV into ``(gene_names, Y)`` with Y genes x samples."""
    path = Path(path)
    rows = _read_tsv_rows(path)
    header = [_strip_cell(c) for c in rows[0]]
    # Optional leading Time / unlabeled column.
    gene_start = 0
    if header and header[0].lower() in {"", "time", "t"}:
        gene_start = 1
    gene_names = header[gene_start:]
    if not gene_names:
        raise ValueError(f"{path} is missing gene headers")
    data_rows: list[list[float]] = []
    for row in rows[1:]:
        cells = [_strip_cell(c) for c in row]
        if not any(cells):
            continue
        values = cells[gene_start : gene_start + len(gene_names)]
        if len(values) != len(gene_names):
            raise ValueError(
                f"{path} row has {len(values)} values, expected {len(gene_names)}"
            )
        try:
            data_rows.append([float(v) for v in values])
        except ValueError as exc:
            raise ValueError(f"{path} contains non-numeric expression values") from exc
    if not data_rows:
        raise ValueError(f"{path} has no expression rows")
    samples_by_genes = np.asarray(data_rows, dtype=np.float64)
    Y = samples_by_genes.T
    return gene_names, Y


def _align_expression(
    gene_names: list[str],
    src_names: list[str],
    Y: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    index = {g: i for i, g in enumerate(src_names)}
    missing = [g for g in gene_names if g not in index]
    if missing:
        raise KeyError(f"expression table missing genes: {missing}")
    order = [index[g] for g in gene_names]
    return np.asarray(Y[order, :], dtype=np.float64)


def build_perturbation_matrix(
    n_genes: int,
    n_samples: int,
    *,
    kind: str,
    gene_index: int | None = None,
) -> npt.NDArray[np.floating]:
    """Build a genes x samples perturbation block.

    Knockouts use ``-1.0`` and knockdowns use ``-0.5`` on the perturbed gene.
    Wild-type and multifactorial samples are zeros (unknown / unperturbed).
    """
    P = np.zeros((n_genes, n_samples), dtype=np.float64)
    kind_l = kind.lower()
    if kind_l in {"wildtype", "multifactorial", "timeseries"}:
        return P
    if gene_index is None:
        raise ValueError(f"{kind} perturbations require gene_index")
    if not 0 <= gene_index < n_genes:
        raise ValueError(f"gene_index {gene_index} out of range for {n_genes} genes")
    if kind_l in {"knockout", "knockouts", "ko"}:
        P[gene_index, :] = KNOCKOUT_VALUE
        return P
    if kind_l in {"knockdown", "knockdowns", "kd"}:
        P[gene_index, :] = KNOCKDOWN_VALUE
        return P
    raise ValueError(f"unknown perturbation kind {kind!r}")


def _ko_kd_blocks(
    Y: npt.NDArray[np.floating],
    n_genes: int,
    kind: str,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Split knockout/knockdown tables into expression and P.

    DREAM4 files are typically wild-type followed by one row per gene, or
    exactly one row per gene. Extra trailing rows are treated as replicates
    of the last layout when the count is a multiple of n or n+1.
    """
    n_samples = int(Y.shape[1])
    P = np.zeros((n_genes, n_samples), dtype=np.float64)
    value = KNOCKOUT_VALUE if kind.startswith("knockout") else KNOCKDOWN_VALUE
    if n_samples == n_genes + 1:
        # First sample is wild-type.
        for i in range(n_genes):
            P[i, i + 1] = value
        return Y, P
    if n_samples == n_genes:
        for i in range(n_genes):
            P[i, i] = value
        return Y, P
    if n_samples % (n_genes + 1) == 0:
        reps = n_samples // (n_genes + 1)
        for r in range(reps):
            base = r * (n_genes + 1)
            for i in range(n_genes):
                P[i, base + i + 1] = value
        return Y, P
    if n_samples % n_genes == 0:
        reps = n_samples // n_genes
        for r in range(reps):
            base = r * n_genes
            for i in range(n_genes):
                P[i, base + i] = value
        return Y, P
    raise ValueError(
        f"{kind} table has {n_samples} samples; expected {n_genes} or {n_genes + 1}"
    )


def _find_sibling(gold_path: Path, kind: str) -> Path | None:
    stem = gold_path.name
    candidate = gold_path.with_name(stem.replace("goldstandard", kind))
    if candidate.exists():
        return candidate
    # Case-insensitive fallback in the same directory.
    lower = kind.lower()
    prefix = stem.lower().replace("goldstandard.tsv", "")
    for path in gold_path.parent.glob("*.tsv"):
        name = path.name.lower()
        if name.startswith(prefix) and lower in name:
            return path
    return None


def load_dream4_network(
    goldstandard: str | Path,
    *,
    include_multifactorial: bool = True,
    include_knockouts: bool = True,
    include_knockdowns: bool = True,
    include_wildtype: bool = True,
) -> Dream4Dataset:
    """Load one DREAM4 network from its gold-standard TSV and sibling tables."""
    gold_path = Path(goldstandard)
    match = _FILE_RE.search(gold_path.name)
    size = int(match.group("size")) if match else 0
    index = int(match.group("idx")) if match else 0

    blocks_Y: list[npt.NDArray[np.floating]] = []
    blocks_P: list[npt.NDArray[np.floating]] = []
    gene_names: list[str] | None = None
    sources: list[str] = []

    def _add_table(kind: str, path: Path | None) -> None:
        nonlocal gene_names
        if path is None:
            return
        names, Y = parse_expression_tsv(path)
        if gene_names is None:
            gene_names = names
        else:
            Y = _align_expression(gene_names, names, Y)
        n = len(gene_names)
        if kind in {"knockouts", "knockdowns"}:
            Y, P = _ko_kd_blocks(Y, n, kind)
        else:
            P = np.zeros((n, Y.shape[1]), dtype=np.float64)
        blocks_Y.append(Y)
        blocks_P.append(P)
        sources.append(kind)

    if include_wildtype:
        _add_table("wildtype", _find_sibling(gold_path, "wildtype"))
    if include_knockouts:
        _add_table("knockouts", _find_sibling(gold_path, "knockouts"))
    if include_knockdowns:
        _add_table("knockdowns", _find_sibling(gold_path, "knockdowns"))
    if include_multifactorial:
        _add_table("multifactorial", _find_sibling(gold_path, "multifactorial"))

    if gene_names is None or not blocks_Y:
        raise FileNotFoundError(
            f"no DREAM4 expression tables found next to {gold_path}"
        )

    A, gene_names = parse_goldstandard(gold_path, gene_names=gene_names)
    Y = np.concatenate(blocks_Y, axis=1)
    P = np.concatenate(blocks_P, axis=1)
    name = gold_path.name.replace("_goldstandard.tsv", "").replace(
        "_goldstandard.TSV", ""
    )
    return Dream4Dataset(
        name=name,
        size=size or int(A.shape[0]),
        index=index,
        gene_names=gene_names,
        A=A,
        Y=Y,
        P=P,
        path=str(gold_path),
        metadata={"sources": sources, "n_samples": int(Y.shape[1])},
    )


def discover_dream4_networks(
    root: str | Path,
    size: int | None = None,
) -> list[Path]:
    """Find DREAM4 gold-standard files under ``root``."""
    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"DREAM4 root not found: {root_path}")
    files = sorted(root_path.rglob("*goldstandard*.tsv"))
    selected: list[Path] = []
    for path in files:
        match = _FILE_RE.search(path.name) or _GOLD_RE.search(path.name)
        if size is not None:
            wanted = int(size)
            if match is not None:
                if int(match.group("size")) != wanted:
                    continue
            else:
                # Directory names like InSilico_Size10; Size10 must not match Size100.
                blob = str(path).lower().replace("_", "").replace("-", "")
                if re.search(rf"size{wanted}(?![0-9])", blob) is None:
                    continue
        selected.append(path)
    return selected


def load_dream4_suite(
    root: str | Path,
    size: int | None = None,
) -> list[Dream4Dataset]:
    """Load every discovered DREAM4 network under ``root``."""
    paths = discover_dream4_networks(root, size=size)
    if not paths:
        raise FileNotFoundError(f"no DREAM4 gold-standard files under {root}")
    return [load_dream4_network(p) for p in paths]
