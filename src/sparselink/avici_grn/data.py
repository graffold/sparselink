"""Synthetic GeneSPIDER / GeneSNAKE + nonlinear Hill-kinetics ODE/SDE data stream.

Strictly synthetic: NEVER reads held-out gs-datasets, .gs_cache, DREAM4, or BEELINE.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from sparselink.avici_grn.features import build_raw_matrix_features
from sparselink.avici_grn.hill_sim import HillRegime, simulate_hill_example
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

# v2 mix: 45% GeneSPIDER (with 45% P-dropout) + 55% Hill-kinetics ODE/SDE
V2_REGIMES: tuple[str, ...] = (
    "bulk",
    "sc_logfc",
    "sc_counts",
    "sc_counts_log1p",
    "hill_mf",
    "hill_kokd",
    "hill_sc",
)
V2_REGIME_PROBS: tuple[float, ...] = (
    0.13,  # gs bulk
    0.13,  # gs sc_logfc
    0.10,  # gs sc_counts
    0.09,  # gs sc_counts_log1p
    0.20,  # hill_mf (P=None)
    0.15,  # hill_kokd (50% with P, 50% P=None)
    0.20,  # hill_sc (P=None)
)
V2_GS_P_DROPOUT = 0.45
VAL_V2_REGIMES: tuple[str, ...] = (
    "gs_bulk_with_p",
    "gs_bulk_no_p",
    "gs_sc_with_p",
    "gs_sc_no_p",
    "hill_mf_no_p",
    "hill_kokd_with_p",
    "hill_kokd_no_p",
    "hill_sc_no_p",
)

# v3 mix: 30% GeneSPIDER (45% P-dropout) + 25% Hill bulk + 15% Hill sc + 30% Hill trajectories
V3_REGIMES: tuple[str, ...] = (
    "bulk",
    "sc_logfc",
    "sc_counts",
    "sc_counts_log1p",
    "hill_mf",
    "hill_kokd",
    "hill_sc",
    "hill_sc_traj",
)
V3_REGIME_PROBS: tuple[float, ...] = (
    0.10,  # gs bulk
    0.08,  # gs sc_logfc
    0.06,  # gs sc_counts
    0.06,  # gs sc_counts_log1p
    0.13,  # hill_mf (P=None)
    0.12,  # hill_kokd (50% with P, 50% P=None)
    0.15,  # hill_sc (P=None)
    0.30,  # hill_sc_traj (P=None)
)
V3_GS_P_DROPOUT = 0.45
VAL_V3_REGIMES: tuple[str, ...] = VAL_V2_REGIMES + ("hill_sc_traj_no_p",)
FeatureTransform = str  # "none" | "qnorm"

__all__ = [
    "TOPOLOGIES",
    "IAA_LEVELS",
    "REGIMES",
    "REGIME_PROBS",
    "V2_REGIMES",
    "V2_REGIME_PROBS",
    "V2_GS_P_DROPOUT",
    "VAL_V2_REGIMES",
    "V3_REGIMES",
    "V3_REGIME_PROBS",
    "V3_GS_P_DROPOUT",
    "VAL_V3_REGIMES",
    "GRNExample",
    "generate_one_example",
    "generate_one_hill_example",
    "generate_one_example_v2",
    "generate_one_example_v3",
    "build_fixed_validation_set",
    "build_fixed_validation_set_v2",
    "build_fixed_validation_set_v3",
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


def _sample_n_nodes_v2(rng: np.random.Generator) -> int:
    """v2 node size distribution: 68% on N>=50, ~23% on N=100."""
    u = float(rng.random())
    if u < 0.20:
        return int(rng.choice([10, 15, 20]))
    if u < 0.32:
        return 30
    if u < 0.55:
        return 50
    if u < 0.77:
        return 75
    return 100


def _sample_n_nodes_traj(rng: np.random.Generator) -> int:
    """Developmental trajectory sizes: 70% N in [5, 24], 30% N in [30, 80]."""
    if float(rng.random()) < 0.70:
        return int(rng.choice([5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 24]))
    return int(rng.choice([30, 40, 50, 65, 80]))


def _build_features(
    Y: npt.NDArray[np.floating],
    P: npt.NDArray[np.floating] | None,
    feature_transform: str = "none",
) -> npt.NDArray[np.float32]:
    if feature_transform == "none":
        return build_raw_matrix_features(Y, P)
    if feature_transform == "qnorm":
        from sparselink.avici_grn.ablations.qnorm_features import (
            build_qnorm_matrix_features,
        )

        return build_qnorm_matrix_features(Y, P)
    raise ValueError("feature_transform must be 'none' or 'qnorm'")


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
    drop_p: bool = False,
    regime_label: str | None = None,
    feature_transform: str = "none",
) -> GRNExample:
    """Generate a single finite synthetic GeneSPIDER GRN example (retries up to 25 times)."""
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

        off = ~np.eye(n, dtype=bool)
        if not np.any(np.abs(A_arr[off]) > 0.0):
            last_err = RuntimeError("empty off-diagonal A")
            continue

        P_in = None if drop_p else P
        feats = _build_features(Y, P_in, feature_transform)
        if not np.all(np.isfinite(feats)):
            last_err = RuntimeError("non-finite feats")
            continue

        return GRNExample(
            feats=feats,
            A=A_arr,
            n_nodes=n,
            n_samples=int(Y.shape[1]),
            regime=regime_label if regime_label is not None else reg,
            topology=topo,
            iaa=iaa_lvl,
            snr=float(snr_val),
            seed=ex_seed,
        )

    raise RuntimeError(
        f"Failed to generate synthetic example after 25 attempts: {last_err}"
    )


def generate_one_hill_example(
    rng: np.random.Generator,
    *,
    n_nodes: int,
    regime: HillRegime,
    topology: str | None = None,
    provide_p: bool | None = None,
    regime_label: str | None = None,
    n_samples: int | None = None,
    feature_transform: str = "none",
) -> GRNExample:
    """Generate a single finite synthetic Hill-kinetics ODE/SDE example."""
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

        feats = _build_features(Y, P, feature_transform)
        if not np.all(np.isfinite(feats)):
            last_err = RuntimeError("non-finite Hill feats")
            continue

        return GRNExample(
            feats=feats,
            A=A_arr,
            n_nodes=n_nodes,
            n_samples=int(Y.shape[1]),
            regime=regime_label if regime_label is not None else regime,
            topology=topo,
            iaa="hill",
            snr=0.0,
            seed=ex_seed,
        )

    raise RuntimeError(f"Failed to generate Hill example after 25 attempts: {last_err}")


def generate_one_example_v2(
    rng: np.random.Generator,
    *,
    feature_transform: str = "none",
) -> GRNExample:
    """Generate one v2 training example: 45% GeneSPIDER (45% P-dropout) + 55% Hill ODE/SDE."""
    n = _sample_n_nodes_v2(rng)
    reg = str(rng.choice(V2_REGIMES, p=V2_REGIME_PROBS))
    if reg in ("hill_mf", "hill_kokd", "hill_sc"):
        return generate_one_hill_example(
            rng,
            n_nodes=n,
            regime=reg,  # type: ignore[arg-type]
            feature_transform=feature_transform,
        )
    drop_p = bool(rng.random() < V2_GS_P_DROPOUT)
    return generate_one_example(
        rng,
        n_nodes=n,
        regime=reg,
        drop_p=drop_p,
        feature_transform=feature_transform,
    )


def generate_one_example_v3(
    rng: np.random.Generator,
    *,
    feature_transform: str = "none",
) -> GRNExample:
    """Generate one v3 example: 30% GS + 25% Hill bulk + 15% Hill sc + 30% Hill sc traj."""
    reg = str(rng.choice(V3_REGIMES, p=V3_REGIME_PROBS))
    if reg == "hill_sc_traj":
        n = _sample_n_nodes_traj(rng)
        return generate_one_hill_example(
            rng,
            n_nodes=n,
            regime="hill_sc_traj",
            feature_transform=feature_transform,
        )
    n = _sample_n_nodes_v2(rng)
    if reg in ("hill_mf", "hill_kokd", "hill_sc"):
        return generate_one_hill_example(
            rng,
            n_nodes=n,
            regime=reg,  # type: ignore[arg-type]
            feature_transform=feature_transform,
        )
    drop_p = bool(rng.random() < V3_GS_P_DROPOUT)
    return generate_one_example(
        rng,
        n_nodes=n,
        regime=reg,
        drop_p=drop_p,
        feature_transform=feature_transform,
    )


def build_fixed_validation_set(seed: int = 20261225) -> list[GRNExample]:
    """Deterministic 48-example synthetic v1 validation set:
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


def build_fixed_validation_set_v2(seed: int = 20261226) -> list[GRNExample]:
    """Deterministic 72-example synthetic v2 validation set across 8 balanced regimes:
    1. gs_bulk_with_p   (9 examples: N=10,50,100 x 3)
    2. gs_bulk_no_p     (9 examples)
    3. gs_sc_with_p     (9 examples: sc_logfc, sc_counts, sc_counts_log1p per size)
    4. gs_sc_no_p       (9 examples: sc_logfc, sc_counts, sc_counts_log1p per size)
    5. hill_mf_no_p     (9 examples)
    6. hill_kokd_with_p (9 examples)
    7. hill_kokd_no_p   (9 examples)
    8. hill_sc_no_p     (9 examples)
    """
    rng = np.random.default_rng(seed)
    examples: list[GRNExample] = []
    sc_sub = ("sc_logfc", "sc_counts", "sc_counts_log1p")
    gs_topos = ("random", "scalefree", "smallworld_scalefree")
    hill_topos = ("hub_tf", "scalefree", "modular")
    sizes = (10, 50, 100)

    idx = 0
    for drop_p, label in ((False, "gs_bulk_with_p"), (True, "gs_bulk_no_p")):
        for n in sizes:
            for topo in gs_topos:
                examples.append(
                    generate_one_example(
                        rng,
                        n_nodes=n,
                        regime="bulk",
                        topology=topo,
                        iaa=IAA_LEVELS[idx % 2],
                        snr=0.01,
                        replicates=3,
                        drop_p=drop_p,
                        regime_label=label,
                    )
                )
                idx += 1

    for drop_p, label in ((False, "gs_sc_with_p"), (True, "gs_sc_no_p")):
        for n in sizes:
            for k, sub_reg in enumerate(sc_sub):
                examples.append(
                    generate_one_example(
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
                    generate_one_hill_example(
                        rng,
                        n_nodes=n,
                        regime=h_reg,
                        topology=topo,
                        provide_p=prov_p,
                        regime_label=label,
                    )
                )

    return examples


def build_fixed_validation_set_v3(seed: int = 20261226) -> list[GRNExample]:
    """Deterministic 84-example v3 validation set: 72 v2 examples + 12 hill_sc_traj."""
    examples = build_fixed_validation_set_v2(seed=seed)
    rng = np.random.default_rng(seed + 777)
    traj_topos = ("cascade_branch", "toggle_multistable", "oscillator_cycle")
    for n in (6, 10, 16, 30):
        for topo in traj_topos:
            examples.append(
                generate_one_hill_example(
                    rng,
                    n_nodes=n,
                    regime="hill_sc_traj",
                    topology=topo,
                    provide_p=False,
                    regime_label="hill_sc_traj_no_p",
                )
            )
    return examples


class AsyncSyntheticStream:
    """Background multi-threaded producer for synthetic GRN examples."""

    def __init__(
        self,
        seed: int = 0,
        num_workers: int = 4,
        queue_size: int = 64,
        data_mix: str = "v1",
        feature_transform: str = "none",
    ) -> None:
        if data_mix not in {"v1", "v2", "v3"}:
            raise ValueError("data_mix must be 'v1', 'v2', or 'v3'")
        if feature_transform not in {"none", "qnorm"}:
            raise ValueError("feature_transform must be 'none' or 'qnorm'")
        self.queue: queue.Queue[GRNExample] = queue.Queue(maxsize=queue_size)
        self.data_mix = data_mix
        self.feature_transform = feature_transform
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
        ft = self.feature_transform
        if self.data_mix == "v3":

            def gen_fn(r: np.random.Generator) -> GRNExample:
                return generate_one_example_v3(r, feature_transform=ft)

        elif self.data_mix == "v2":

            def gen_fn(r: np.random.Generator) -> GRNExample:
                return generate_one_example_v2(r, feature_transform=ft)

        else:

            def gen_fn(r: np.random.Generator) -> GRNExample:
                return generate_one_example(r, feature_transform=ft)

        while not self._stop.is_set():
            try:
                ex = gen_fn(rng)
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
