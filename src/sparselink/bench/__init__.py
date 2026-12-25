"""sparselink.bench - Benchmarking for network inference algorithms."""

from sparselink.bench.beeline import (
    BeelineDataset,
    BeelineMetrics,
    evaluate_beeline,
    load_beeline_dataset,
    load_beeline_suite,
)
from sparselink.bench.dream4 import (
    Dream4Dataset,
    load_dream4_network,
    load_dream4_suite,
    parse_goldstandard,
)
from sparselink.bench.genespider import (
    BulkDataset,
    generate_grn,
    generate_topology,
    iaa,
    simulate_bulk,
    snr_l,
    snr_phi,
    stabilize,
    static_gain,
)
from sparselink.bench.grn_benchmark import run_beeline_benchmark, run_dream4_benchmark
from sparselink.bench.gs_loader import (
    GsBenchmarkLoader,
    HeldOutDataset,
    HeldOutNetwork,
    load_dataset_file,
    load_network_file,
)
from sparselink.bench.metrics import MetricsResult, evaluate
from sparselink.bench.runner import run_benchmark, run_heldout_benchmark
from sparselink.bench.scdata import SingleCellDataset, simulate_single_cell
from sparselink.bench.synthetic import generate_data, generate_network

__all__ = [
    "MetricsResult",
    "generate_network",
    "generate_data",
    "evaluate",
    "run_benchmark",
    "run_heldout_benchmark",
    "BulkDataset",
    "generate_grn",
    "generate_topology",
    "simulate_bulk",
    "stabilize",
    "static_gain",
    "snr_l",
    "snr_phi",
    "iaa",
    "SingleCellDataset",
    "simulate_single_cell",
    "GsBenchmarkLoader",
    "HeldOutDataset",
    "HeldOutNetwork",
    "load_dataset_file",
    "load_network_file",
    "Dream4Dataset",
    "load_dream4_network",
    "load_dream4_suite",
    "parse_goldstandard",
    "BeelineDataset",
    "BeelineMetrics",
    "evaluate_beeline",
    "load_beeline_dataset",
    "load_beeline_suite",
    "run_dream4_benchmark",
    "run_beeline_benchmark",
]
