"""GeneSPIDER / GeneSNAKE synthetic GRN and bulk perturbation data.

This module generates *training* networks and datasets that follow the
GeneSPIDER MATLAB toolbox (`sonnhammergrni/genespider`). Held-out
Bitbucket ``gs-datasets`` / ``gs-networks`` files are loaded separately
by :mod:`sparselink.bench.gs_loader` and must never be mixed into
training streams.

Conventions match MATLAB GeneSPIDER:

* ``G = -pinv(A)`` (static gain)
* ``X_true = G (P + F)``, ``Y = X_true + E``
* ``SNR_L`` uses ``alpha = 0.01`` and ``chi2.ppf(0.99, N*M)``
* ``IAA = cond(A)``
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from scipy.stats import chi2 as chi2_dist

Topology = Literal["random", "scalefree", "smallworld", "smallworld_scalefree"]
IAALevel = Literal["low", "high"]

GENESPIDER_ALPHA = 0.01
SNR_TAG_TO_SNR_L: dict[str, float] = {
    "SNR10": 0.01,
    "SNR1000": 1.0,
    "SNR100000": 100.0,
}

__all__ = [
    "GENESPIDER_ALPHA",
    "SNR_TAG_TO_SNR_L",
    "BulkDataset",
    "iaa",
    "snr_l",
    "snr_phi",
    "static_gain",
    "stabilize",
    "generate_topology",
    "generate_grn",
    "perturbation_design",
    "noise_std_snr_l",
    "simulate_bulk",
]


@dataclass
class BulkDataset:
    """GeneSPIDER bulk perturbation dataset (genes x experiments)."""

    A: npt.NDArray[np.floating]
    G: npt.NDArray[np.floating]
    P: npt.NDArray[np.floating]
    Y: npt.NDArray[np.floating]
    E: npt.NDArray[np.floating]
    F: npt.NDArray[np.floating]
    X_true: npt.NDArray[np.floating]
    lambda_: float
    snr_l: float
    iaa: float
    metadata: dict[str, Any] = field(default_factory=dict)


def static_gain(A: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """Return the GeneSPIDER static gain ``G = -pinv(A)``."""
    return np.asarray(-np.linalg.pinv(np.asarray(A, dtype=float)), dtype=float)


def iaa(A: npt.NDArray[np.floating]) -> float:
    """Interampatteness: ``IAA = cond(A)``."""
    return float(np.linalg.cond(np.asarray(A, dtype=float)))


def _chi2_threshold(n_obs: int, alpha: float = GENESPIDER_ALPHA) -> float:
    return float(chi2_dist.ppf(1.0 - alpha, n_obs))


def snr_l(
    X_true: npt.NDArray[np.floating],
    lambda_: float,
    alpha: float = GENESPIDER_ALPHA,
) -> float:
    """GeneSPIDER ``SNR_L`` from true response and noise variance.

    ``SNR_L = sigma_min(X_true) / sqrt(chi2_{1-alpha}(numel(X_true)) * lambda)``
    """
    X = np.asarray(X_true, dtype=float)
    sigma = float(np.min(np.linalg.svd(X, compute_uv=False)))
    denom = np.sqrt(_chi2_threshold(X.size, alpha) * float(lambda_))
    if denom == 0.0:
        return float("inf")
    return float(sigma / denom)


def snr_phi(
    X_true: npt.NDArray[np.floating],
    E: npt.NDArray[np.floating],
) -> float:
    """GeneSPIDER ``SNR_Phi_true = sigma_min(X_true) / sigma_max(E)``."""
    s_x = float(
        np.min(np.linalg.svd(np.asarray(X_true, dtype=float), compute_uv=False))
    )
    s_e = float(np.max(np.linalg.svd(np.asarray(E, dtype=float), compute_uv=False)))
    if s_e == 0.0:
        return float("inf")
    return s_x / s_e


def noise_std_snr_l(
    X_true: npt.NDArray[np.floating],
    snr: float,
    alpha: float = GENESPIDER_ALPHA,
) -> float:
    """Noise standard deviation ``stdE`` matching ``datastruct.noise`` SNR_L."""
    if snr <= 0.0:
        raise ValueError("SNR_L must be positive")
    X = np.asarray(X_true, dtype=float)
    sigma = float(np.min(np.linalg.svd(X, compute_uv=False)))
    return float(sigma / (snr * np.sqrt(_chi2_threshold(X.size, alpha))))


def perturbation_design(
    n_nodes: int,
    replicates: int = 3,
    sign: float = 1.0,
    P: npt.NDArray[np.floating] | None = None,
) -> npt.NDArray[np.floating]:
    """Build a perturbation matrix ``P`` (genes x experiments).

    Default GeneSPIDER / gs-datasets design: ``replicates`` copies of
    ``sign * I_N`` so ``M = replicates * N``. Pass ``P`` for a general
    multi-gene design. ``sign=-1`` yields knockdowns.
    """
    if P is not None:
        P_arr = np.asarray(P, dtype=float)
        if P_arr.ndim != 2 or P_arr.shape[0] != n_nodes:
            raise ValueError("P must have shape (n_nodes, n_experiments)")
        return P_arr
    if replicates < 1:
        raise ValueError("replicates must be >= 1")
    return np.tile(sign * np.eye(n_nodes, dtype=float), (1, replicates))


def _as_rng(seed: int | np.random.Generator | None) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def _random_topology(
    n: int, sparsity: float, rng: np.random.Generator
) -> npt.NDArray[np.floating]:
    """Directed Erdős–Rényi network with Gaussian weights."""
    mask = rng.random((n, n)) < sparsity
    np.fill_diagonal(mask, False)
    weights = rng.standard_normal((n, n))
    return np.where(mask, weights, 0.0).astype(np.float64)


def _scalefree_topology(
    n: int,
    sparsity: float,
    rng: np.random.Generator,
    seed_network: npt.NDArray[np.floating] | None = None,
) -> npt.NDArray[np.floating]:
    """Directed scale-free network via preferential attachment."""
    m = max(1, int(round(sparsity * n / 2.0)))
    A = np.zeros((n, n), dtype=float)
    start = 0
    if seed_network is not None:
        seed_A = np.asarray(seed_network, dtype=float)
        k = min(n, seed_A.shape[0])
        A[:k, :k] = seed_A[:k, :k]
        np.fill_diagonal(A, 0.0)
        start = k
    else:
        core = min(n, max(m + 1, 2))
        for i in range(core):
            for j in range(core):
                if i != j:
                    A[i, j] = rng.standard_normal()
        start = core

    for new_node in range(start, n):
        degrees = np.sum(np.abs(A[:new_node, :new_node]) > 0, axis=1).astype(float)
        total = float(degrees.sum())
        probs = np.ones(new_node) / new_node if total == 0.0 else degrees / total
        n_targets = min(m, new_node)
        targets = rng.choice(new_node, size=n_targets, replace=False, p=probs)
        for t in targets:
            if rng.random() < 0.5:
                A[new_node, int(t)] = rng.standard_normal()
            else:
                A[int(t), new_node] = rng.standard_normal()
    np.fill_diagonal(A, 0.0)
    return A


def _scalefree2_topology(
    n: int,
    sparsity: float,
    rng: np.random.Generator,
    alpha: float = 1.2,
    pasign: float = 0.62,
) -> npt.NDArray[np.floating]:
    """GeneSNAKE / GeneSPIDER ``scalefree2`` (defaults alpha=1.2, pasign=0.62).

    ``sparsity`` is interpreted as mean degree if ``>= 1``, else as
    ``sparsity * N`` mean degree, matching MATLAB ``S``.
    """
    mean_degree = sparsity if sparsity >= 1.0 else max(sparsity * n, 1.0)
    target = max(mean_degree - 1.0, 0.5)
    A = np.zeros((n, n), dtype=float)
    # Seed a single undirected link.
    a, b = rng.choice(n, size=2, replace=False)
    edges: list[tuple[int, int]] = [(int(a), int(b))]

    def _degrees() -> tuple[np.ndarray, np.ndarray]:
        deg = np.zeros(n, dtype=float)
        present = np.zeros(n, dtype=bool)
        for u, v in edges:
            deg[u] += 1.0
            deg[v] += 1.0
            present[u] = True
            present[v] = True
        return deg, present

    guard = 0
    while True:
        deg, present = _degrees()
        avg = float(deg.sum() / n) / 2.0
        if avg >= target or guard > n * n * 20:
            break
        guard += 1
        nodes = np.flatnonzero(present)
        weights = np.power(deg[nodes] / deg[nodes].sum(), alpha)
        weights = weights / weights.sum()
        rich = int(rng.choice(nodes, p=weights))
        missing = np.flatnonzero(~present)
        if missing.size:
            nxt = int(rng.choice(missing))
        else:
            candidates = np.array([i for i in range(n) if i != rich], dtype=int)
            nxt = int(rng.choice(candidates))
        pair = (rich, nxt)
        undirected = {(min(u, v), max(u, v)) for u, v in edges}
        key = (min(pair), max(pair))
        if key in undirected:
            continue
        edges.append(pair)

    for src, dst in edges:
        val = 1.0 if rng.random() <= pasign else -1.0
        # MATLAB: A(nc, nr) with regulators in columns (from -> to).
        A[dst, src] = val
    np.fill_diagonal(A, 0.0)
    return A


def _smallworld_topology(
    n: int,
    sparsity: float,
    rng: np.random.Generator,
    rewire: float = 0.3,
) -> npt.NDArray[np.floating]:
    """Directed Watts–Strogatz small-world network with Gaussian weights."""
    k = max(2, int(round(sparsity * n)))
    if k % 2 == 1:
        k += 1
    k = min(k, n - 1 if (n - 1) % 2 == 0 else n - 2)
    k = max(k, 2)
    A = np.zeros((n, n), dtype=float)
    half = k // 2
    for i in range(n):
        for j in range(1, half + 1):
            A[i, (i + j) % n] = 1.0
            A[i, (i - j) % n] = 1.0
    for i in range(n):
        for j in range(1, half + 1):
            target = (i + j) % n
            if A[i, target] == 0.0 or rng.random() >= rewire:
                continue
            A[i, target] = 0.0
            A[target, i] = 0.0
            candidates = [t for t in range(n) if t != i and A[i, t] == 0.0]
            if not candidates:
                A[i, target] = 1.0
                A[target, i] = 1.0
                continue
            new_t = int(rng.choice(candidates))
            if rng.random() < 0.5:
                A[i, new_t] = 1.0
                A[new_t, i] = 1.0
            else:
                A[i, new_t] = 1.0
                others = [t for t in range(n) if t != i and A[t, i] == 0.0]
                if others:
                    A[int(rng.choice(others)), i] = 1.0
    weights = rng.standard_normal((n, n))
    A = np.where(A != 0.0, weights, 0.0)
    np.fill_diagonal(A, 0.0)
    return A.astype(np.float64)


def generate_topology(
    n_nodes: int,
    topology: Topology | str = "random",
    sparsity: float = 0.2,
    seed: int | None = None,
    alpha: float = 1.2,
    pasign: float = 0.62,
    scalefree_style: Literal["genespiders", "genesnake"] = "genespiders",
) -> npt.NDArray[np.floating]:
    """Generate an unstabilized directed topology (zero diagonal)."""
    if n_nodes < 2:
        raise ValueError("n_nodes must be >= 2")
    rng = _as_rng(seed)
    if topology == "random":
        return _random_topology(n_nodes, sparsity, rng)
    if topology == "scalefree":
        if scalefree_style == "genesnake":
            return _scalefree2_topology(
                n_nodes, sparsity, rng, alpha=alpha, pasign=pasign
            )
        return _scalefree_topology(n_nodes, sparsity, rng)
    if topology == "smallworld":
        return _smallworld_topology(n_nodes, sparsity, rng)
    if topology == "smallworld_scalefree":
        sw = _smallworld_topology(n_nodes, sparsity, rng)
        # Seed preferential attachment with the small-world graph, then
        # continue adding scale-free links (GeneSPIDER SW-SF construction).
        grown = _scalefree_topology(n_nodes, sparsity, rng, seed_network=sw)
        # Keep union of edges so the seed small-world structure remains.
        union = np.where(np.abs(sw) > 0.0, sw, grown)
        np.fill_diagonal(union, 0.0)
        return union
    raise ValueError(
        "topology must be one of random, scalefree, smallworld, smallworld_scalefree"
    )


def _iaa_bounds(iaa_level: IAALevel) -> tuple[float, float, float, float]:
    """Return (Gamma, Epsilon, Psi, Shi) matching MATLAB stabilize.m."""
    if iaa_level == "low":
        gamma, eps = -10.0, -0.01
    elif iaa_level == "high":
        gamma, eps = -100.0, -0.01
    else:
        raise ValueError("iaa must be 'low' or 'high'")
    psi = gamma * 0.9
    shi = eps * 1.1
    return gamma, eps, psi, shi


def _heterogeneous_diagonal(
    off: npt.NDArray[np.floating],
    rng: np.random.Generator,
    spread: float,
) -> npt.NDArray[np.floating]:
    """Gershgorin-style heterogeneous negative diagonal."""
    n = off.shape[0]
    diag = np.zeros(n, dtype=float)
    for i in range(n):
        radius = 0.5 * (
            float(np.sum(np.abs(off[i, :]))) + float(np.sum(np.abs(off[:, i])))
        )
        diag[i] = -(radius + 0.05 + spread * float(rng.random()) * (1.0 + radius))
    return diag


def _max_real_eig(A: npt.NDArray[np.floating]) -> float:
    vals = np.linalg.eigvals(np.asarray(A, dtype=float))
    if not np.all(np.isfinite(vals)):
        return float("inf")
    return float(np.max(np.real(vals)))


def _is_stable(A: npt.NDArray[np.floating]) -> bool:
    return _max_real_eig(A) < -1e-10


def _hurwitz_shift(
    A: npt.NDArray[np.floating],
    margin: float = 1e-3,
) -> npt.NDArray[np.floating]:
    """Shift the diagonal more negative until the matrix is Hurwitz."""
    M = np.array(A, dtype=float, copy=True)
    for _ in range(6):
        re = _max_real_eig(M)
        if not np.isfinite(re):
            return M
        if re < -1e-10:
            np.fill_diagonal(M, np.minimum(np.diag(M), -1e-8))
            return M
        np.fill_diagonal(M, np.diag(M) - (re + margin))
    np.fill_diagonal(M, np.minimum(np.diag(M), -1e-8))
    return M


def _usable_grn(A: npt.NDArray[np.floating], iaa_level: IAALevel | str) -> bool:
    """Return True when ``A`` is finite and Hurwitz; high IAA also needs cond > 2N."""
    M = np.asarray(A, dtype=float)
    if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] < 2:
        return False
    if not np.all(np.isfinite(M)):
        return False
    if not np.all(np.diag(M) < 0.0):
        return False
    if not _is_stable(M):
        return False
    cond = float(np.linalg.cond(M))
    if not np.isfinite(cond):
        return False
    n = M.shape[0]
    if iaa_level == "high":
        return bool(cond > 2.0 * n)
    if iaa_level == "low":
        return True
    return False


def _stabilize_numpy(
    Atilde: npt.NDArray[np.floating],
    iaa_level: IAALevel,
    rng: np.random.Generator,
    keep_sign: bool,
) -> npt.NDArray[np.floating]:
    """Sparsity-preserving NumPy/SciPy stabilizer with IAA targeting."""
    n = Atilde.shape[0]
    off0 = np.array(Atilde, dtype=float, copy=True)
    np.fill_diagonal(off0, 0.0)
    signs = np.sign(off0)

    if iaa_level == "high":
        off0 = 10.0 * off0  # MATLAB high-IAA scaling
        best: npt.NDArray[np.floating] | None = None
        best_cond = -1.0
        target = 2.0 * n
        shrinks = (1.0, 0.45, 0.2, 0.08, 0.03)
        for _restart in range(4):
            for scale in np.geomspace(0.35, 80.0, 36):
                off = off0 * float(scale)
                if keep_sign:
                    off = np.abs(off) * signs
                base_diag = _heterogeneous_diagonal(off, rng, spread=1.0)
                order = np.argsort(np.abs(base_diag))
                for shrink in shrinks:
                    diag = np.array(base_diag, dtype=float, copy=True)
                    diag[order[0]] *= float(shrink)
                    diag[order[-1]] *= 1.8
                    diag = np.minimum(diag, -1e-6)
                    M = off.copy()
                    np.fill_diagonal(M, diag)
                    if not np.all(np.isfinite(M)):
                        continue
                    if not _is_stable(M):
                        # Diagonal IAA stretching can break Gershgorin
                        # dominance; recover Hurwitz without touching
                        # off-diagonal sparsity or signs.
                        M = _hurwitz_shift(M)
                    if not _is_stable(M) or not np.all(np.isfinite(M)):
                        continue
                    cond = float(np.linalg.cond(M))
                    if not np.isfinite(cond):
                        continue
                    if cond > best_cond:
                        best, best_cond = np.asarray(M, dtype=float), cond
                    if cond > target:
                        return np.asarray(M, dtype=float)
        if best is None or best_cond <= target:
            raise RuntimeError("high-IAA stabilization failed")
        return np.asarray(best, dtype=float)

    best_low: npt.NDArray[np.floating] | None = None
    best_low_cond = float("inf")
    for scale in np.geomspace(1.0, 0.02, 30):
        off = off0 * float(scale)
        if keep_sign:
            off = np.abs(off) * signs
        diag = _heterogeneous_diagonal(off, rng, spread=0.12)
        ratio = float(np.max(np.abs(diag)) / max(float(np.min(np.abs(diag))), 1e-12))
        if ratio >= n / 2.0:
            mu = float(np.mean(diag))
            diag = mu + 0.35 * (diag - mu)
        M = off.copy()
        np.fill_diagonal(M, diag)
        if not np.all(np.isfinite(M)):
            continue
        if not _is_stable(M):
            M = _hurwitz_shift(M)
        if not _is_stable(M) or not np.all(np.isfinite(M)):
            continue
        cond = float(np.linalg.cond(M))
        if not np.isfinite(cond):
            continue
        if cond < best_low_cond:
            best_low, best_low_cond = M, cond
        if cond < n / 2.0:
            return np.asarray(M, dtype=float)
    if best_low is None:
        raise RuntimeError("low-IAA stabilization failed")
    return np.asarray(best_low, dtype=float)


def _stabilize_cvxpy(
    Atilde: npt.NDArray[np.floating],
    iaa_level: IAALevel,
    keep_sign: bool,
) -> npt.NDArray[np.floating] | None:
    """Optional CVXPY SDP matching MATLAB stabilize.m; None if unavailable."""
    try:
        import cvxpy as cp
    except ImportError:
        return None

    gamma, epsilon, psi, shi = _iaa_bounds(iaa_level)
    A_work = np.array(Atilde, dtype=float, copy=True)
    if iaa_level == "high":
        A_work = 10.0 * A_work
    n = A_work.shape[0]
    sparse_mask = np.abs(A_work) < 1e-4
    D = cp.Variable((n, n))
    g = cp.Variable()
    e = cp.Variable()
    A_new = A_work + D
    sym = A_new + A_new.T
    constraints: list[Any] = [
        g * np.eye(n) <= sym,
        sym <= e * np.eye(n),
        gamma <= g,
        g <= psi,
        shi <= e,
        e <= epsilon,
        D[sparse_mask] == 0,
    ]
    if keep_sign:
        constraints.append(A_new[A_work > 1e-4] >= 0)
        constraints.append(A_new[A_work < -1e-4] <= 0)
    problem = cp.Problem(cp.Minimize(cp.norm(D, "fro")), constraints)
    try:
        problem.solve(solver=cp.SCS, verbose=False)
    except Exception:
        return None
    if D.value is None or problem.status not in {"optimal", "optimal_inaccurate"}:
        return None
    return np.asarray(A_work + D.value, dtype=float)


def stabilize(
    A: npt.NDArray[np.floating],
    iaa: IAALevel | str = "low",
    sign: bool = False,
    seed: int | None = None,
    use_cvxpy: bool = True,
) -> npt.NDArray[np.floating]:
    """Stabilize a GRN with GeneSPIDER IAA targeting.

    Matches MATLAB ``datastruct.stabilize`` bounds:

    * ``iaa='low'``: ``Gamma=-10``, ``eps=-0.01``, target ``cond(A) < N/2``
    * ``iaa='high'``: ``Gamma=-100``, ``eps=-0.01``, ``Atilde *= 10``,
      target ``cond(A) > 2N``

    Off-diagonal zeros are preserved. Diagonals are heterogeneous and
    negative. CVXPY is used when installed and ``use_cvxpy=True``;
    otherwise a NumPy/SciPy Lyapunov/Gershgorin path is used.
    """
    if iaa not in {"low", "high"}:
        raise ValueError("iaa must be 'low' or 'high'")
    iaa_level: IAALevel = "low" if iaa == "low" else "high"
    Atilde = np.array(A, dtype=float, copy=True)
    if Atilde.ndim != 2 or Atilde.shape[0] != Atilde.shape[1]:
        raise ValueError("A must be a square matrix")
    rng = _as_rng(seed)

    if use_cvxpy:
        solved = _stabilize_cvxpy(Atilde, iaa_level, keep_sign=sign)
        if solved is not None:
            n = solved.shape[0]
            cond = float(np.linalg.cond(solved))
            ok_low = iaa_level == "low" and cond < n / 2.0 and _is_stable(solved)
            ok_high = iaa_level == "high" and cond > 2.0 * n and _is_stable(solved)
            if ok_low or ok_high:
                return solved
    return _stabilize_numpy(Atilde, iaa_level, rng, keep_sign=sign)


def generate_grn(
    n_nodes: int,
    topology: Topology | str = "random",
    sparsity: float = 0.2,
    iaa: IAALevel | str = "low",
    seed: int | None = None,
    alpha: float = 1.2,
    pasign: float = 0.62,
    scalefree_style: Literal["genespiders", "genesnake"] = "genespiders",
    sign: bool = False,
    use_cvxpy: bool = False,
) -> npt.NDArray[np.floating]:
    """Generate a stable GeneSPIDER-style GRN with negative diagonal."""
    if iaa not in {"low", "high"}:
        raise ValueError("iaa must be 'low' or 'high'")
    rng = np.random.default_rng(seed)
    last_error: Exception | None = None
    for attempt in range(16):
        if attempt == 0 and not isinstance(seed, np.random.Generator):
            draw_seed: int | None = seed
        else:
            draw_seed = int(rng.integers(0, 2**31 - 1))
        A = generate_topology(
            n_nodes,
            topology=topology,
            sparsity=sparsity,
            seed=draw_seed,
            alpha=alpha,
            pasign=pasign,
            scalefree_style=scalefree_style,
        )
        # MATLAB generators place negative self-loops before stabilize.
        np.fill_diagonal(A, -1.0)
        try:
            stable = stabilize(
                A, iaa=iaa, sign=sign, seed=draw_seed, use_cvxpy=use_cvxpy
            )
        except RuntimeError as exc:
            last_error = exc
            continue
        if _usable_grn(stable, iaa):
            if sign:
                off = ~np.eye(n_nodes, dtype=bool)
                mask = (np.abs(A) > 0.0) & off
                if not np.all(np.sign(stable[mask]) == np.sign(A[mask])):
                    last_error = RuntimeError("sign-preserving stabilization failed")
                    continue
            return stable
        last_error = RuntimeError("stabilized GRN failed stability/IAA/finite checks")
    raise RuntimeError(
        "generate_grn failed to produce a stable finite GRN after 16 draws"
    ) from last_error


def simulate_bulk(
    A: npt.NDArray[np.floating],
    snr_l_target: float = 0.01,
    replicates: int = 3,
    P: npt.NDArray[np.floating] | None = None,
    perturbation_noise: bool = False,
    seed: int | None = None,
    sign: float = 1.0,
) -> BulkDataset:
    """Simulate bulk GeneSPIDER data ``Y = G (P + F) + E`` at target ``SNR_L``."""
    A_arr = np.asarray(A, dtype=float)
    n = A_arr.shape[0]
    rng = _as_rng(seed)
    G = static_gain(A_arr)
    P_arr = perturbation_design(n, replicates=replicates, sign=sign, P=P)
    F = np.zeros_like(P_arr)
    if perturbation_noise:
        # Placeholder variance; rescaled after lambda is known.
        F = rng.standard_normal(P_arr.shape)
    X_true = G @ (P_arr + F)
    std_e = noise_std_snr_l(X_true, snr_l_target)
    lambda_ = std_e**2
    if perturbation_noise:
        F = std_e * F
        X_true = G @ (P_arr + F)
        std_e = noise_std_snr_l(X_true, snr_l_target)
        lambda_ = std_e**2
    E = std_e * rng.standard_normal(P_arr.shape)
    Y = X_true + E
    return BulkDataset(
        A=A_arr,
        G=G,
        P=P_arr,
        Y=Y,
        E=E,
        F=F,
        X_true=X_true,
        lambda_=float(lambda_),
        snr_l=snr_l(X_true, lambda_),
        iaa=iaa(A_arr),
        metadata={
            "replicates": replicates,
            "snr_l_target": snr_l_target,
            "alpha": GENESPIDER_ALPHA,
            "held_out": False,
        },
    )
