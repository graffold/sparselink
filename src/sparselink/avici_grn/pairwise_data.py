"""Strictly synthetic data stream for PairwiseGRNModel.

Uses ONLY our own simulators (GeneSPIDER / GeneSNAKE + Hill ODE/SDE + Hill sc_traj).
NEVER reads BEELINE, BoolODE, GeneNetWeaver, DREAM4, or held-out GeneSPIDER datasets.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from sparselink.avici_grn.data import (
    IAA_LEVELS,
    TOPOLOGIES,
    _sample_n_nodes_traj,
    _sample_n_nodes_v2,
    _sample_snr,
    _sample_sparsity,
)
from sparselink.avici_grn.hill_sim import HillRegime, simulate_hill_example
from sparselink.avici_grn.pairwise_features import compute_pairwise_features
from sparselink.bench.genespider import generate_grn, simulate_bulk
from sparselink.bench.scdata import simulate_single_cell

# Pairwise training mix used on the M1 (not the main-model --data-mix CLI).
PAIRWISE_REGIMES: tuple[str, ...] = (
    "bulk",
    "sc_logfc",
    "sc_counts",
    "sc_counts_log1p",
    "hill_mf",
    "hill_kokd",
    "hill_sc",
    "hill_sc_traj",
)
PAIRWISE_REGIME_PROBS: tuple[float, ...] = (
    0.10,
    0.08,
    0.06,
    0.06,
    0.13,
    0.12,
    0.20,
    0.25,
)
PAIRWISE_GS_P_DROPOUT = 0.45

FeatureFn = Callable[
    [npt.NDArray[np.floating], npt.NDArray[np.floating] | None],
    npt.NDArray[np.float32],
]

__all__ = [
    "PAIRWISE_REGIMES",
    "PAIRWISE_REGIME_PROBS",
    "PairwiseExample",
    "generate_gs_pairwise",
    "generate_hill_pairwise",
    "generate_one_pairwise",
    "build_pairwise_val_set",
    "AsyncPairwiseStream",
]


@dataclass
class PairwiseExample:
    E: npt.NDArray[np.float32]
    A: npt.NDArray[np.float32]
    n_nodes: int
    n_samples: int
    regime: str
    topology: str
    seed: int


def _feature_fn(feature_set: str) -> FeatureFn:
    if feature_set == "pairwise18":
        return lambda Y, P: compute_pairwise_features(Y, P)
    if feature_set == "spike29":
        from sparselink.avici_grn.ablations.spike_features import (
            compute_spike_pairwise_features,
        )

        return lambda Y, P: compute_spike_pairwise_features(Y, P)
    raise ValueError("feature_set must be 'pairwise18' or 'spike29'")


def generate_gs_pairwise(
    rng: np.random.Generator,
    *,
    n_nodes: int,
    regime: str,
    topology: str | None = None,
    iaa: str | None = None,
    snr: float | None = None,
    replicates: int | None = None,
    disper: float | None = None,
    drop_p: bool = False,
    regime_label: str | None = None,
    feature_set: str = "pairwise18",
) -> PairwiseExample:
    feat = _feature_fn(feature_set)
    last_err: Exception | None = None
    for _ in range(25):
        topo = topology if topology is not None else str(rng.choice(TOPOLOGIES))
        iaa_lvl = iaa if iaa is not None else str(rng.choice(IAA_LEVELS))
        snr_val = snr if snr is not None else _sample_snr(rng)
        if replicates is not None:
            reps = replicates
        elif n_nodes <= 50:
            reps = int(rng.choice([2, 3, 5]))
        else:
            reps = int(rng.choice([2, 3, 4]))
        sparsity = _sample_sparsity(n_nodes, rng)
        ex_seed = int(rng.integers(0, 2**31 - 1))
        try:
            A = generate_grn(
                n_nodes=n_nodes,
                topology=topo,
                sparsity=sparsity,
                iaa=iaa_lvl,
                seed=ex_seed,
                use_cvxpy=False,
            )
            if regime == "bulk":
                ds = simulate_bulk(
                    A, snr_l_target=snr_val, replicates=reps, seed=ex_seed
                )
                Y = np.asarray(ds.Y, dtype=np.float64)
                P = np.asarray(ds.P, dtype=np.float64)
            else:
                disp = (
                    disper if disper is not None else float(rng.choice([0.5, 1.0, 2.0]))
                )
                ds_min = float(rng.uniform(0.2, 0.4))
                ds_max = min(0.85, ds_min + float(rng.uniform(0.15, 0.35)))
                raw_flag = regime in ("sc_counts", "sc_counts_log1p")
                sc = simulate_single_cell(
                    A,
                    snr=max(snr_val, 0.005),
                    snrc=max(snr_val, 0.005),
                    raw_counts=raw_flag,
                    disper=disp,
                    ds_min=ds_min,
                    ds_max=ds_max,
                    replicates=reps,
                    seed=ex_seed,
                )
                Y = np.asarray(sc.Y, dtype=np.float64)
                P = np.asarray(sc.P, dtype=np.float64)
                if regime == "sc_counts_log1p":
                    Y = np.log1p(np.clip(np.where(np.isfinite(Y), Y, 0.0), 0.0, 1e12))
        except (
            RuntimeError,
            ValueError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ) as exc:
            last_err = exc
            continue

        A_arr = np.asarray(A, dtype=np.float32)
        off = ~np.eye(n_nodes, dtype=bool)
        if not np.all(np.isfinite(A_arr)) or not np.any(np.abs(A_arr[off]) > 0.0):
            last_err = RuntimeError("invalid GS A")
            continue
        P_in = None if drop_p else P
        E = feat(Y, P_in)
        if not np.all(np.isfinite(E)):
            last_err = RuntimeError("non-finite GS E")
            continue
        return PairwiseExample(
            E=E,
            A=A_arr,
            n_nodes=n_nodes,
            n_samples=int(Y.shape[1]),
            regime=regime_label if regime_label is not None else regime,
            topology=topo,
            seed=ex_seed,
        )
    raise RuntimeError(f"Failed GS pairwise example: {last_err}")


def generate_hill_pairwise(
    rng: np.random.Generator,
    *,
    n_nodes: int,
    regime: HillRegime,
    topology: str | None = None,
    provide_p: bool | None = None,
    regime_label: str | None = None,
    n_samples: int | None = None,
    feature_set: str = "pairwise18",
) -> PairwiseExample:
    feat = _feature_fn(feature_set)
    last_err: Exception | None = None
    for _ in range(25):
        ex_seed = int(rng.integers(0, 2**31 - 1))
        ex_rng = np.random.default_rng(ex_seed)
        try:
            Y, P, A, topo = simulate_hill_example(
                ex_rng,
                n_nodes=n_nodes,
                regime=regime,
                topology=topology,
                provide_p=provide_p,
                n_samples=n_samples,
            )
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            last_err = exc
            continue
        A_arr = np.asarray(A, dtype=np.float32)
        off = ~np.eye(n_nodes, dtype=bool)
        if not np.all(np.isfinite(A_arr)) or not np.any(np.abs(A_arr[off]) > 0.0):
            last_err = RuntimeError("invalid Hill A")
            continue
        E = feat(Y, P)
        if not np.all(np.isfinite(E)):
            last_err = RuntimeError("non-finite Hill E")
            continue
        return PairwiseExample(
            E=E,
            A=A_arr,
            n_nodes=n_nodes,
            n_samples=int(Y.shape[1]),
            regime=regime_label if regime_label is not None else regime,
            topology=topo,
            seed=ex_seed,
        )
    raise RuntimeError(f"Failed Hill pairwise example: {last_err}")


def generate_one_pairwise(
    rng: np.random.Generator,
    *,
    feature_set: str = "pairwise18",
) -> PairwiseExample:
    """Sample one pairwise example from the M1 pairwise synthetic mix."""
    reg = str(rng.choice(PAIRWISE_REGIMES, p=PAIRWISE_REGIME_PROBS))
    if reg == "hill_sc_traj":
        n = _sample_n_nodes_traj(rng)
        n_samp: int | None = None
        if n <= 25 and float(rng.random()) < 0.35:
            n_samp = int(rng.choice([384, 512, 800]))
        elif n <= 50 and float(rng.random()) < 0.25:
            n_samp = int(rng.choice([384, 512]))
        return generate_hill_pairwise(
            rng,
            n_nodes=n,
            regime="hill_sc_traj",
            n_samples=n_samp,
            feature_set=feature_set,
        )
    n = _sample_n_nodes_v2(rng)
    if reg in ("hill_mf", "hill_kokd", "hill_sc"):
        n_samp = None
        if reg == "hill_sc" and n <= 50 and float(rng.random()) < 0.30:
            n_samp = int(rng.choice([384, 512]))
        return generate_hill_pairwise(
            rng,
            n_nodes=n,
            regime=reg,  # type: ignore[arg-type]
            n_samples=n_samp,
            feature_set=feature_set,
        )
    drop_p = bool(rng.random() < PAIRWISE_GS_P_DROPOUT)
    return generate_gs_pairwise(
        rng, n_nodes=n, regime=reg, drop_p=drop_p, feature_set=feature_set
    )


def build_pairwise_val_set(
    seed: int = 20261226,
    *,
    feature_set: str = "pairwise18",
) -> list[PairwiseExample]:
    """Deterministic 84-example synthetic validation set matching v3."""
    rng = np.random.default_rng(seed)
    examples: list[PairwiseExample] = []
    sc_sub = ("sc_logfc", "sc_counts", "sc_counts_log1p")
    gs_topos = ("random", "scalefree", "smallworld_scalefree")
    hill_topos = ("hub_tf", "scalefree", "modular")
    sizes = (10, 50, 100)
    idx = 0
    for drop_p, label in ((False, "gs_bulk_with_p"), (True, "gs_bulk_no_p")):
        for n in sizes:
            for topo in gs_topos:
                examples.append(
                    generate_gs_pairwise(
                        rng,
                        n_nodes=n,
                        regime="bulk",
                        topology=topo,
                        iaa=IAA_LEVELS[idx % 2],
                        snr=0.01,
                        replicates=3,
                        drop_p=drop_p,
                        regime_label=label,
                        feature_set=feature_set,
                    )
                )
                idx += 1
    for drop_p, label in ((False, "gs_sc_with_p"), (True, "gs_sc_no_p")):
        for n in sizes:
            for k, sub_reg in enumerate(sc_sub):
                examples.append(
                    generate_gs_pairwise(
                        rng,
                        n_nodes=n,
                        regime=sub_reg,
                        topology=gs_topos[k],
                        iaa=IAA_LEVELS[idx % 2],
                        snr=0.01,
                        replicates=3,
                        disper=1.0,
                        drop_p=drop_p,
                        regime_label=label,
                        feature_set=feature_set,
                    )
                )
                idx += 1
    hill_specs: list[tuple[HillRegime, bool | None, str]] = [
        ("hill_mf", False, "hill_mf_no_p"),
        ("hill_kokd", True, "hill_kokd_with_p"),
        ("hill_kokd", False, "hill_kokd_no_p"),
        ("hill_sc", False, "hill_sc_no_p"),
    ]
    for h_reg, prov_p, label in hill_specs:
        for n in sizes:
            for topo in hill_topos:
                examples.append(
                    generate_hill_pairwise(
                        rng,
                        n_nodes=n,
                        regime=h_reg,
                        topology=topo,
                        provide_p=prov_p,
                        regime_label=label,
                        feature_set=feature_set,
                    )
                )
    rng_t = np.random.default_rng(seed + 777)
    for n in (6, 10, 16, 30):
        for topo in ("cascade_branch", "toggle_multistable", "oscillator_cycle"):
            examples.append(
                generate_hill_pairwise(
                    rng_t,
                    n_nodes=n,
                    regime="hill_sc_traj",
                    topology=topo,
                    provide_p=False,
                    regime_label="hill_sc_traj_no_p",
                    feature_set=feature_set,
                )
            )
    return examples


class AsyncPairwiseStream:
    """Multi-threaded synthetic producer for PairwiseExample."""

    def __init__(
        self,
        seed: int = 0,
        num_workers: int = 6,
        queue_size: int = 128,
        feature_set: str = "pairwise18",
    ) -> None:
        self.queue: queue.Queue[PairwiseExample] = queue.Queue(maxsize=queue_size)
        self.feature_set = feature_set
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        ss = np.random.SeedSequence(seed)
        for i, cs in enumerate(ss.spawn(num_workers)):
            t = threading.Thread(
                target=self._worker,
                args=(np.random.default_rng(cs),),
                name=f"pw-worker-{i}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def _worker(self, rng: np.random.Generator) -> None:
        while not self._stop.is_set():
            try:
                ex = generate_one_pairwise(rng, feature_set=self.feature_set)
            except Exception:
                continue
            while not self._stop.is_set():
                try:
                    self.queue.put(ex, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next(self) -> PairwiseExample:
        return self.queue.get()

    def close(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1.0)
