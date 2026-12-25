"""Coverage for comparison, export, and PIDC helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sparselink.bench.comparison import (
    edge_rank_correlation,
    jaccard_index,
    network_distance,
    shared_edges,
)
from sparselink.bench.export import to_csv, to_cytoscape_json, to_edge_list, to_networkx
from sparselink.methods.pidc import PIDCMethod


def test_comparison_helpers() -> None:
    A = np.array([[0.0, 0.8, 0.0], [0.1, 0.0, 0.7], [0.0, 0.2, 0.0]])
    B = np.array([[0.0, 0.9, 0.0], [0.0, 0.0, 0.6], [0.3, 0.0, 0.0]])
    assert 0.0 <= jaccard_index(A, B) <= 1.0
    assert jaccard_index(np.zeros((3, 3)), np.zeros((3, 3))) == 0.0
    corr = edge_rank_correlation(A, B)
    assert np.isfinite(corr)
    shared = shared_edges(A, B, top_k=2)
    assert isinstance(shared, set)
    assert network_distance(A, A) == 0.0


def test_export_helpers(tmp_path: Path) -> None:
    adj = np.array([[0.0, 0.5, 0.0], [0.0, 0.0, 0.2], [0.1, 0.0, 0.0]])
    df = to_edge_list(adj, gene_names=["A", "B", "C"], threshold=0.15)
    assert set(df.columns) == {"source", "target", "weight"}
    assert len(df) == 2
    payload = to_cytoscape_json(adj, gene_names=["A", "B", "C"])
    assert len(payload["nodes"]) == 3
    out = tmp_path / "edges.csv"
    to_csv(adj, str(out), gene_names=["A", "B", "C"])
    assert out.exists()
    nx = pytest.importorskip("networkx")
    graph = to_networkx(adj, gene_names=["A", "B", "C"])
    assert graph.number_of_nodes() == 3
    assert nx.is_directed(graph)


def test_pidc_fit() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 6))
    result = PIDCMethod(n_bins=5).fit(X)
    assert result.adjacency_matrix.shape == (6, 6)
    np.testing.assert_allclose(np.diag(result.adjacency_matrix), 0.0)
