"""Pipeline runner: run N methods on M datasets and collect metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import sparselink.methods  # noqa: F401
from sparselink.bench.genespider import generate_grn, simulate_bulk
from sparselink.bench.gs_loader import HeldOutDataset, HeldOutNetwork
from sparselink.bench.metrics import MetricsResult, evaluate
from sparselink.bench.synthetic import generate_data, generate_network
from sparselink.registry import get_method

# Methods whose ``fit(X, y)`` uses the perturbation / target matrix.
PERTURBATION_AWARE_METHODS = frozenset(
    {
        "lsco",
        "lasso",
        "elastic_net",
        "ridge",
        "lasso_cv",
        "ensemble",
        "neural_grn",
        "avici_grn",
    }
)


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark run."""

    methods: list[str]
    n_datasets: int = 5
    n_nodes: int = 20
    n_samples: int = 100
    topology: str = "random"
    sparsity: float = 0.2
    noise_std: float = 0.1
    seed: int = 42
    perturbation: bool = False
    snr_l: float = 0.01
    iaa: str = "low"
    replicates: int = 3


@dataclass
class BenchmarkResult:
    """Single result row."""

    method: str
    dataset_idx: int
    metrics: MetricsResult


def _method_accepts_y(method_name: str) -> bool:
    return method_name in PERTURBATION_AWARE_METHODS


def fit_perturbation_method(
    method_name: str,
    Y: np.ndarray,
    P: np.ndarray,
) -> np.ndarray:
    """Fit a method on GeneSPIDER perturbation data.

    Passes ``X = Y.T`` (experiments x genes) and, for methods that use
    ``y``, ``y = P.T``. Returns the predicted adjacency matrix.
    """
    method = get_method(method_name)()
    X = np.asarray(Y, dtype=float).T
    y = np.asarray(P, dtype=float).T
    if _method_accepts_y(method_name):
        result = method.fit(X, y)
    else:
        result = method.fit(X)
    return np.asarray(result.adjacency_matrix, dtype=float)


def run_benchmark(config: BenchmarkConfig) -> list[BenchmarkResult]:
    """Run benchmark: N methods x M datasets.

    Observational mode (default) is unchanged: ``generate_network`` +
    ``generate_data`` and ``method.fit(X)``.

    When ``config.perturbation`` is True, GeneSPIDER bulk data are
    generated and perturbation-aware methods receive ``X = Y.T``,
    ``y = P.T``. Evaluation is against the ground-truth GRN ``A``.

    Args:
        config: BenchmarkConfig specifying methods, datasets, and parameters.

    Returns:
        List of BenchmarkResult for each (method, dataset) pair.
    """
    results: list[BenchmarkResult] = []
    rng = np.random.default_rng(config.seed)

    for ds_idx in range(config.n_datasets):
        ds_seed = int(rng.integers(0, 2**31))
        if config.perturbation:
            true_net = generate_grn(
                config.n_nodes,
                topology=config.topology,
                sparsity=config.sparsity,
                iaa=config.iaa,
                seed=ds_seed,
            )
            bulk = simulate_bulk(
                true_net,
                snr_l_target=config.snr_l,
                replicates=config.replicates,
                seed=ds_seed,
            )
            for method_name in config.methods:
                predicted = fit_perturbation_method(method_name, bulk.Y, bulk.P)
                metrics = evaluate(true_net, predicted)
                results.append(
                    BenchmarkResult(
                        method=method_name, dataset_idx=ds_idx, metrics=metrics
                    )
                )
            continue

        true_net = generate_network(
            config.n_nodes,
            topology=config.topology,
            sparsity=config.sparsity,
            seed=ds_seed,
        )
        X = generate_data(
            true_net,
            n_samples=config.n_samples,
            noise_std=config.noise_std,
            seed=ds_seed,
        )

        for method_name in config.methods:
            method_cls = get_method(method_name)
            method = method_cls()
            result = method.fit(X)
            metrics = evaluate(true_net, result.adjacency_matrix)
            results.append(
                BenchmarkResult(method=method_name, dataset_idx=ds_idx, metrics=metrics)
            )

    return results


def run_heldout_benchmark(
    methods: list[str],
    datasets: list[HeldOutDataset],
    networks: list[HeldOutNetwork],
) -> list[BenchmarkResult]:
    """Evaluate methods on held-out gs-datasets / gs-networks pairs.

    Datasets are matched to networks by ``dataset.network_name``. This
    path is evaluation-only and must not be used as a training stream.
    """
    by_name = {net.name: net for net in networks}
    results: list[BenchmarkResult] = []
    for ds_idx, dataset in enumerate(datasets):
        if not dataset.held_out:
            raise ValueError("run_heldout_benchmark requires held-out datasets")
        network = by_name.get(dataset.network_name)
        if network is None:
            raise KeyError(f"no held-out network named {dataset.network_name!r}")
        for method_name in methods:
            predicted = fit_perturbation_method(method_name, dataset.Y, dataset.P)
            metrics = evaluate(network.A, predicted)
            results.append(
                BenchmarkResult(method=method_name, dataset_idx=ds_idx, metrics=metrics)
            )
    return results
