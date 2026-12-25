"""Synthetic GeneSPIDER / GeneSNAKE data stream and fixed validation set.

Strictly synthetic: NEVER reads held-out gs-datasets or .gs_cache.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from sparselink.avici_grn.features import build_raw_matrix_features
from sparselink.bench.genespider import generate_grn, simulate_bulk
from sparselink.bench.scdata import simulate_single_cell

TOPOLOGIES: tuple[str, ...] = (
    "random",
    "scalefree",
    "smallworld",
    "smallworld_scalefree",
)
IAA_LEVELS: tuple[str, ...] = ("low", "high")
REGIMES: tuple[str, ...] = ("bulk", "sc_logfc", "sc_counts", "sc_counts_log1p")
REGIME_PROBS: tuple[float, ...] = (0.25, 0.35, 0.25, 0.15)

__all__ = [
    "TOPOLOGIES",
    "IAA_LEVELS",
    "REGIMES",
    "REGIME_PROBS",
    "GRNExample",
    "generate_one_example",
    "build_fixed_validation_set",
    "AsyncSyntheticStream",
]


@dataclass
class GRNExample:
    feats: npt.NDArray[np.float32]  # (N, M, C)
    A: npt.NDArray[np.float32]  # (N, N)
    n_nodes: int
    n_samples: int
    regime: str
    topology: str
    iaa: str
    snr: float
    seed: int


def _sample_n_nodes(rng: np.random.Generator) -> int:
    u = float(rng.random())
    if u < 0.25:
        return int(rng.choice([10, 15, 20]))
    if u < 0.70:
        return int(rng.choice([30, 50]))
    return int(rng.choice([75, 100]))


def _sample_sparsity(n_nodes: int, rng: np.random.Generator) -> float:
    if n_nodes <= 15:
        return float(rng.uniform(0.15, 0.35))
    if n_nodes <= 30:
        return float(rng.uniform(0.08, 0.22))
    return float(rng.uniform(0.04, 0.15))


def _sample_snr(rng: np.random.Generator) -> float:
    u = float(rng.random())
    if u < 0.20:
        return 0.01
    if u < 0.70:
        return float(np.exp(rng.uniform(np.log(0.005), np.log(0.05))))
    return float(np.exp(rng.uniform(np.log(0.005), np.log(1.0))))


def generate_one_example(
    rng: np.random.Generator,
    *,
    n_nodes: int | None = None,
    regime: str | None = None,
    topology: str | None = None,
    iaa: str | None = None,
    snr: float | None = None,
    replicates: int | None = None,
    disper: float | None = None,
) -> GRNExample:
    """Generate a single finite synthetic GRN example (retries up to 25 times)."""
    last_err: Exception | None = None
    for _ in range(25):
        n = n_nodes if n_nodes is not None else _sample_n_nodes(rng)
        reg = regime if regime is not None else str(rng.choice(REGIMES, p=REGIME_PROBS))
        topo = topology if topology is not None else str(rng.choice(TOPOLOGIES))
        iaa_lvl = iaa if iaa is not None else str(rng.choice(IAA_LEVELS))
        snr_val = snr if snr is not None else _sample_snr(rng)
        if replicates is not None:
            reps = replicates
        elif n <= 50:
            reps = int(rng.choice([2, 3, 5]))
        else:
            reps = int(rng.choice([2, 3, 4]))

        sparsity = _sample_sparsity(n, rng)
        ex_seed = int(rng.integers(0, 2**31 - 1))

        try:
            A = generate_grn(
                n_nodes=n,
                topology=topo,
                sparsity=sparsity,
                iaa=iaa_lvl,
                seed=ex_seed,
                use_cvxpy=False,
            )
            if reg == "bulk":
                ds = simulate_bulk(
                    A,
                    snr_l_target=snr_val,
                    replicates=reps,
                    seed=ex_seed,
                )
                Y = np.asarray(ds.Y, dtype=np.float64)
                P = np.asarray(ds.P, dtype=np.float64)
            else:
                disp = (
                    disper if disper is not None else float(rng.choice([0.5, 1.0, 2.0]))
                )
                ds_min = float(rng.uniform(0.2, 0.4))
                ds_max = min(0.85, ds_min + float(rng.uniform(0.15, 0.35)))
                raw_flag = reg in ("sc_counts", "sc_counts_log1p")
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
                if reg == "sc_counts_log1p":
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
        if not np.all(np.isfinite(A_arr)):
            last_err = RuntimeError("non-finite A")
            continue

        # Ensure at least 1 off-diagonal positive edge
        off = ~np.eye(n, dtype=bool)
        if not np.any(np.abs(A_arr[off]) > 0.0):
            last_err = RuntimeError("empty off-diagonal A")
            continue

        feats = build_raw_matrix_features(Y, P)
        if not np.all(np.isfinite(feats)):
            last_err = RuntimeError("non-finite feats")
            continue

        return GRNExample(
            feats=feats,
            A=A_arr,
            n_nodes=n,
            n_samples=int(Y.shape[1]),
            regime=reg,
            topology=topo,
            iaa=iaa_lvl,
            snr=float(snr_val),
            seed=ex_seed,
        )

    raise RuntimeError(
        f"Failed to generate synthetic example after 25 attempts: {last_err}"
    )


def build_fixed_validation_set(seed: int = 20261225) -> list[GRNExample]:
    """Deterministic 48-example synthetic validation set:
    4 regimes x 3 sizes (10, 50, 100) x 4 topologies = 48 examples at SNR=0.01.
    """
    rng = np.random.default_rng(seed)
    examples: list[GRNExample] = []
    idx = 0
    for reg in REGIMES:
        for n in (10, 50, 100):
            for topo in TOPOLOGIES:
                iaa_lvl = IAA_LEVELS[idx % 2]
                ex = generate_one_example(
                    rng,
                    n_nodes=n,
                    regime=reg,
                    topology=topo,
                    iaa=iaa_lvl,
                    snr=0.01,
                    replicates=3,
                    disper=1.0,
                )
                examples.append(ex)
                idx += 1
    return examples


class AsyncSyntheticStream:
    """Background multi-threaded producer for synthetic GRN examples."""

    def __init__(
        self, seed: int = 0, num_workers: int = 4, queue_size: int = 64
    ) -> None:
        self.queue: queue.Queue[GRNExample] = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        ss = np.random.SeedSequence(seed)
        child_seeds = ss.spawn(num_workers)
        for i, cs in enumerate(child_seeds):
            t = threading.Thread(
                target=self._worker,
                args=(np.random.default_rng(cs),),
                name=f"synth-worker-{i}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def _worker(self, rng: np.random.Generator) -> None:
        while not self._stop.is_set():
            try:
                ex = generate_one_example(rng)
            except Exception:
                continue
            while not self._stop.is_set():
                try:
                    self.queue.put(ex, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def next(self) -> GRNExample:
        return self.queue.get()

    def close(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1.0)
