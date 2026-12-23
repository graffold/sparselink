"""Single-cell GeneSPIDER simulator (port of MATLAB ``datastruct.scdata``).

Perturb-seq sparse-``P`` / UMI simulation is intentionally omitted from
this module; the returned dataclass is structured so a later PR can add
those fields without breaking callers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.stats import nbinom

from sparselink.bench.genespider import (
    GENESPIDER_ALPHA,
    noise_std_snr_l,
    perturbation_design,
    static_gain,
)

__all__ = ["SingleCellDataset", "simulate_single_cell", "dropout_probability"]


@dataclass
class SingleCellDataset:
    """Single-cell simulation outputs (genes x cells)."""

    Y: npt.NDArray[np.floating]
    X: npt.NDArray[np.floating]
    X_counts: npt.NDArray[np.floating]
    dropout_mask: npt.NDArray[np.floating]
    control_counts: npt.NDArray[np.floating]
    P: npt.NDArray[np.floating]
    Eg: npt.NDArray[np.floating]
    A: npt.NDArray[np.floating]
    G: npt.NDArray[np.floating]
    raw_counts: bool
    metadata: dict[str, Any] = field(default_factory=dict)


def dropout_probability(
    mean_counts: npt.NDArray[np.floating],
    disper: float = 1.0,
) -> npt.NDArray[np.floating]:
    """Svensson-style mean-dependent dropout probability ``P(k=0)``."""
    if disper <= 0.0:
        raise ValueError("disper must be positive")
    me = np.abs(np.asarray(mean_counts, dtype=float))
    inv_d = 1.0 / disper
    pk0 = (inv_d / (me + inv_d)) ** inv_d
    return np.minimum(pk0, 1.0)


def _cluster_indicators(n_cells: int, n_clusts: int) -> npt.NDArray[np.floating]:
    """Primary clusters plus all pairwise unions, matching scdata.m."""
    if n_clusts < 1:
        raise ValueError("n_clusts must be >= 1")
    base = n_cells // n_clusts
    sizes = [base] * n_clusts
    remainder = n_cells - base * n_clusts
    sizes[-1] += remainder
    blocks = []
    for size in sizes:
        blocks.append(np.ones((size, 1), dtype=float))
    # MATLAB blkdiag then transpose -> clusters x cells
    primary = np.zeros((n_clusts, n_cells), dtype=float)
    start = 0
    for i, size in enumerate(sizes):
        primary[i, start : start + size] = 1.0
        start += size
    pairs: list[np.ndarray] = []
    for i in range(n_clusts):
        for j in range(i + 1, n_clusts):
            pairs.append(primary[i] + primary[j])
    if pairs:
        return np.vstack([primary, np.stack(pairs, axis=0)])
    return primary


def simulate_single_cell(
    A: npt.NDArray[np.floating],
    P: npt.NDArray[np.floating] | None = None,
    snr: float = 0.1,
    snrc: float = 0.1,
    raw_counts: bool = True,
    negbin_prob: float = 0.5,
    disper: float = 1.0,
    n_clusts: int = 5,
    logbase: float = 10.0,
    ds_min: float = 0.3,
    ds_max: float = 0.6,
    replicates: int = 3,
    seed: int | None = None,
    right_tail: float = 2.0,
) -> SingleCellDataset:
    """Simulate perturbed single-cell data following MATLAB ``scdata.m``.

    Starts from the steady-state response ``X = G P + E_g``, reverses the
    log-fold change with ``logbase ** X``, builds cluster-modulated
    log-normal pseudo-controls, forms pseudo-counts, then applies
    mean-dependent dropout.
    """
    A_arr = np.asarray(A, dtype=float)
    n = A_arr.shape[0]
    rng = np.random.default_rng(seed)
    G = static_gain(A_arr)
    P_arr = perturbation_design(n, replicates=replicates, P=P)
    n_cells = P_arr.shape[1]

    shuffle = rng.permutation(n_cells)
    P_shuf = P_arr[:, shuffle]

    X_clean = G @ P_shuf
    X2_clean = np.power(logbase, X_clean)
    gene_var = np.var(X2_clean, axis=1, ddof=1)

    std_e = noise_std_snr_l(X_clean, snr, alpha=GENESPIDER_ALPHA)
    Eg = std_e * rng.standard_normal(P_shuf.shape)
    X = X_clean + Eg

    clusters = _cluster_indicators(n_cells, n_clusts)

    # MATLAB nbinrnd(1, p) == number of failures before 1 success.
    psc = nbinom.rvs(1, negbin_prob, size=n, random_state=rng).astype(float)
    psc = psc + rng.random(n)
    psc = np.sort(psc)
    psc = np.power(psc, right_tail)

    X2 = np.power(logbase, X)
    order = np.argsort(gene_var)
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(n)
    psc2 = psc[ranks]

    std_c = noise_std_snr_l(X2, snrc, alpha=GENESPIDER_ALPHA)
    sC = np.zeros_like(P_shuf)
    log_sigma = float(np.log(std_c + 1.0))
    n_cluster_rows = clusters.shape[0]
    for i in range(n):
        tcl = clusters[int(rng.integers(0, n_cluster_rows))]
        tm = float(max(psc2[i], 1e-8))
        rr1 = float(rng.random())
        rr2 = float(rng.random())
        m1 = tm + tm * ((ds_max - ds_min) * rr1 + ds_min)
        m2 = tm - tm * ((ds_max - ds_min) * rr2 + ds_min)
        m2 = m2 + m2 * (float(np.sum(tcl == 0)) / float(len(tcl)))
        m1 = max(m1, 1e-8)
        m2 = max(m2, 1e-8)
        in_mask = tcl == 1
        out_mask = ~in_mask
        n_in = int(np.sum(in_mask))
        n_out = int(np.sum(out_mask))
        if n_in:
            sC[i, in_mask] = np.round(
                rng.lognormal(mean=np.log(m1), sigma=log_sigma, size=n_in)
            )
        if n_out:
            sC[i, out_mask] = np.round(
                rng.lognormal(mean=np.log(m2), sigma=log_sigma, size=n_out)
            )

    X3 = np.round(X2 * sC)
    pk0 = dropout_probability(np.mean(X3, axis=1), disper=disper)
    ziE = rng.binomial(1, 1.0 - pk0[:, None], size=P_shuf.shape).astype(float)

    if raw_counts:
        Y = X3 * ziE
    else:
        Y = X3 * ziE
        with np.errstate(divide="ignore", invalid="ignore"):
            Y = np.abs(Y / sC)
        Y = np.nan_to_num(Y, nan=0.0)
        nz = Y != 0
        Y_fc = np.zeros_like(Y)
        Y_fc[nz] = np.log(Y[nz] + np.finfo(float).eps) / np.log(logbase)
        Y = Y_fc

    inverse = np.argsort(shuffle)
    X3 = X3[:, inverse]
    X = X[:, inverse]
    Y = Y[:, inverse]
    sC = sC[:, inverse]
    ziE = ziE[:, inverse]
    Eg = Eg[:, inverse]
    ziE[X3 == 0] = 0.0

    return SingleCellDataset(
        Y=Y,
        X=X,
        X_counts=X3,
        dropout_mask=ziE,
        control_counts=sC,
        P=P_arr,
        Eg=Eg,
        A=A_arr,
        G=G,
        raw_counts=raw_counts,
        metadata={
            "snr": snr,
            "snrc": snrc,
            "n_clusts": n_clusts,
            "logbase": logbase,
            "disper": disper,
            "held_out": False,
            "perturb_seq": False,
        },
    )
