"""Knockout-spike channels appended to the 18 pairwise channels.

All channels are computed from Y only. Orientation: E[i, j] is edge j -> i.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from sparselink.avici_grn.pairwise_features import compute_pairwise_features

SPIKE_CHANNEL_NAMES: tuple[str, ...] = (
    "neg_spike_resp_within",
    "neg_spike_absresp_within",
    "neg_spike_resp_gene",
    "pos_spike_resp_gene",
    "reg_min_gene_z",
    "tgt_min_gene_z",
    "extreme_sample_resp",
    "extreme_sample_reg_z",
    "neg_tail_product",
    "spike_flag_frac_reg",
    "sample_contrast_corr",
)
SPIKE_FEAT_DIM = 18 + len(SPIKE_CHANNEL_NAMES)

__all__ = [
    "SPIKE_CHANNEL_NAMES",
    "SPIKE_FEAT_DIM",
    "compute_spike_channels",
    "compute_spike_pairwise_features",
]


def _scale_rows(Y: np.ndarray, axis: int) -> np.ndarray:
    med = np.median(Y, axis=axis, keepdims=True)
    mad = np.median(np.abs(Y - med), axis=axis, keepdims=True) * 1.4826
    std = np.std(Y, axis=axis, keepdims=True)
    scale = np.where(mad > 1e-8, mad, np.where(std > 1e-8, std, 1.0))
    return np.asarray((Y - med) / scale)


def _weighted_resp(Zt: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    den = W.sum(axis=1)
    resp = (Zt @ W.T) / np.maximum(den[None, :], 1e-9)
    resp = np.where(den[None, :] > 1e-9, resp, 0.0)
    absresp = (np.abs(Zt) @ W.T) / np.maximum(den[None, :], 1e-9)
    absresp = np.where(den[None, :] > 1e-9, absresp, 0.0)
    return resp, absresp


def compute_spike_channels(
    Y: npt.NDArray[np.floating],
) -> npt.NDArray[np.float64]:
    Y_arr = np.asarray(Y, dtype=np.float64)
    N, M = Y_arr.shape
    off = 1.0 - np.eye(N)
    if N == 0 or M == 0:
        return np.zeros((N, N, len(SPIKE_CHANNEL_NAMES)))
    Yc = np.where(np.isfinite(Y_arr), Y_arr, 0.0)
    is_count = bool(Yc.size > 0 and np.min(Yc) >= 0.0 and np.max(Yc) > 50.0)
    Yt = np.log1p(np.clip(Yc, 0.0, 1e12)) if is_count else Yc
    Zg = np.clip(_scale_rows(Yt, axis=1), -10.0, 10.0)
    Zs = np.clip(_scale_rows(Yt, axis=0), -10.0, 10.0)
    Wn = np.clip(-Zs - 2.5, 0.0, 8.0)
    r_within, a_within = _weighted_resp(Zg, Wn)
    Wg_neg = np.clip(-Zg - 2.0, 0.0, 8.0)
    Wg_pos = np.clip(Zg - 2.0, 0.0, 8.0)
    r_gene_neg, _ = _weighted_resp(Zg, Wg_neg)
    r_gene_pos, _ = _weighted_resp(Zg, Wg_pos)
    reg_min = Zg.min(axis=1)
    m_star = np.argmin(Zg, axis=1)
    ext_resp = Zg[:, m_star]
    ext_reg = np.broadcast_to(Zg[np.arange(N), m_star][None, :], (N, N))
    tail = (Zg @ np.maximum(-Zg, 0.0).T) / np.sqrt(float(M))
    flag_frac = (Zs < -3.0).mean(axis=1)
    Zs_c = Zs - Zs.mean(axis=1, keepdims=True)
    Zs_n = Zs_c / (np.linalg.norm(Zs_c, axis=1, keepdims=True) + 1e-9)
    contrast_corr = Zs_n @ Zs_n.T
    chans = [
        r_within,
        a_within,
        r_gene_neg,
        r_gene_pos,
        np.broadcast_to(reg_min[None, :], (N, N)),
        np.broadcast_to(reg_min[:, None], (N, N)),
        ext_resp,
        ext_reg,
        tail,
        np.broadcast_to(flag_frac[None, :], (N, N)),
        contrast_corr,
    ]
    out = np.stack([np.clip(c, -5.0, 5.0) * off for c in chans], axis=-1)
    return np.asarray(
        np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float64
    )


def compute_spike_pairwise_features(
    Y: npt.NDArray[np.floating],
    P: npt.NDArray[np.floating] | None = None,
    n_bins: int = 8,
) -> npt.NDArray[np.float32]:
    base = compute_pairwise_features(Y, P, n_bins=n_bins).astype(np.float64)
    sp = compute_spike_channels(Y)
    out = np.concatenate([base, sp], axis=-1)
    N = out.shape[0]
    out[np.arange(N), np.arange(N), :] = 0.0
    return np.asarray(out, dtype=np.float32)
