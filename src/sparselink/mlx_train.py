"""Local MLX training and held-out evaluation for ``neural_grn``.

Training draws exclusively from the synthetic GeneSPIDER / scdata
generators. The Bitbucket ``gs_loader`` path is evaluation-only.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from sparselink.bench.genespider import generate_grn, simulate_bulk
from sparselink.bench.gs_loader import GsBenchmarkLoader
from sparselink.bench.metrics import MetricsResult, evaluate
from sparselink.bench.scdata import simulate_single_cell
from sparselink.methods.neural_grn import (
    HAS_MLX,
    NeuralGRNMethod,
    NeuralGRNModel,
    default_model_config,
    save_neural_grn_checkpoint,
)
from sparselink.methods.neural_grn_features import build_grn_features
from sparselink.registry import get_method

TrainMode = Literal["bulk", "single-cell", "mixed"]
TOPOLOGIES: tuple[str, ...] = (
    "random",
    "scalefree",
    "smallworld",
    "smallworld_scalefree",
)
IAA_LEVELS: tuple[str, ...] = ("low", "high")
DEFAULT_SIZES: tuple[int, ...] = (10, 50, 100)
SNR_L_MIN = 0.005
SNR_L_MAX = 100.0
NOISY_SNR_L = 0.1
VAL_SNR_L = 0.01

__all__ = [
    "TOPOLOGIES",
    "SyntheticExample",
    "SyntheticCurriculum",
    "sample_snr_l",
    "train_main",
    "eval_main",
    "build_train_parser",
    "build_eval_parser",
]


@dataclass
class SyntheticExample:
    """One on-the-fly training / validation network."""

    X: npt.NDArray[np.float64]
    y: npt.NDArray[np.float64]
    A: npt.NDArray[np.float64]
    n_nodes: int
    topology: str
    iaa: str
    snr_l: float
    mode: str
    seed: int


def sample_snr_l(rng: np.random.Generator, noisy_weight: float = 0.55) -> float:
    """Log-uniform ``SNR_L`` on ``[0.005, 100]`` with extra mass on ``<= 0.1``."""
    if rng.random() < noisy_weight:
        lo, hi = np.log(SNR_L_MIN), np.log(NOISY_SNR_L)
    else:
        lo, hi = np.log(SNR_L_MIN), np.log(SNR_L_MAX)
    return float(np.exp(rng.uniform(lo, hi)))


def _sparsity_for_n(n_nodes: int, rng: np.random.Generator) -> float:
    if n_nodes <= 10:
        return float(rng.uniform(0.15, 0.35))
    return float(rng.uniform(0.05, 0.20))


def _sizes_for_step(step: int, curriculum: bool) -> tuple[int, ...]:
    if not curriculum:
        return DEFAULT_SIZES
    if step < 200:
        return (10,)
    if step < 600:
        return (10, 50)
    return DEFAULT_SIZES


class SyntheticCurriculum:
    """On-the-fly GeneSPIDER / scdata stream. Never reads held-out gs-datasets."""

    def __init__(
        self,
        mode: TrainMode = "mixed",
        seed: int = 0,
        curriculum: bool = True,
    ) -> None:
        if mode not in {"bulk", "single-cell", "mixed"}:
            raise ValueError("mode must be bulk, single-cell, or mixed")
        self.mode = mode
        self.curriculum = curriculum
        self.rng = np.random.default_rng(seed)
        self.step = 0

    def _choose_mode(self) -> str:
        if self.mode != "mixed":
            return self.mode
        return "single-cell" if self.rng.random() < 0.5 else "bulk"

    def sample(self, *, validation: bool = False) -> SyntheticExample:
        last_error: Exception | None = None
        for _attempt in range(20):
            sizes = (
                (10, 50) if validation else _sizes_for_step(self.step, self.curriculum)
            )
            n_nodes = int(self.rng.choice(sizes))
            topology = str(self.rng.choice(TOPOLOGIES))
            iaa = str(self.rng.choice(IAA_LEVELS))
            snr = VAL_SNR_L if validation else sample_snr_l(self.rng)
            example_seed = int(self.rng.integers(0, 2**31 - 1))
            mode = self._choose_mode()
            sparsity = _sparsity_for_n(n_nodes, self.rng)
            try:
                A = generate_grn(
                    n_nodes,
                    topology=topology,
                    sparsity=sparsity,
                    iaa=iaa,
                    seed=example_seed,
                )
                if mode == "single-cell":
                    sc = simulate_single_cell(
                        A,
                        snr=max(snr, SNR_L_MIN),
                        snrc=max(snr, SNR_L_MIN),
                        raw_counts=False,
                        replicates=3,
                        seed=example_seed,
                    )
                    X = np.asarray(sc.Y.T, dtype=np.float64)
                    y = np.asarray(sc.P.T, dtype=np.float64)
                else:
                    bulk = simulate_bulk(
                        A, snr_l_target=snr, replicates=3, seed=example_seed
                    )
                    X = np.asarray(bulk.Y.T, dtype=np.float64)
                    y = np.asarray(bulk.P.T, dtype=np.float64)
            except (
                RuntimeError,
                ValueError,
                FloatingPointError,
                np.linalg.LinAlgError,
            ) as exc:
                last_error = exc
                continue
            A_arr = np.asarray(A, dtype=np.float64)
            if not (
                np.all(np.isfinite(A_arr))
                and np.all(np.isfinite(X))
                and np.all(np.isfinite(y))
            ):
                last_error = RuntimeError("non-finite synthetic draw")
                continue
            if not validation:
                self.step += 1
            return SyntheticExample(
                X=X,
                y=y,
                A=A_arr,
                n_nodes=n_nodes,
                topology=topology,
                iaa=iaa,
                snr_l=snr,
                mode=mode,
                seed=example_seed,
            )
        raise RuntimeError(
            "failed to draw a stable finite synthetic network after 20 attempts"
        ) from last_error

    def stream(self) -> Iterator[SyntheticExample]:
        while True:
            yield self.sample()


def _require_mlx() -> Any:
    if not HAS_MLX:
        raise ImportError(
            "train-grn / eval-grn neural inference requires MLX. "
            "Install with: pip install sparselink[mlx]"
        )
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    return mx, nn, optim


def _offdiag_mask(n: int) -> np.ndarray:
    return ~np.eye(n, dtype=bool)


def grn_loss_numpy(
    logits: npt.NDArray[np.floating],
    weights: npt.NDArray[np.floating],
    A: npt.NDArray[np.floating],
    focal_gamma: float = 2.0,
    huber_delta: float = 1.0,
    l1_lambda: float = 1e-4,
) -> float:
    """NumPy reference loss used by tests and logging."""
    n = A.shape[0]
    mask = _offdiag_mask(n)
    y = (np.abs(A[mask]) > 0).astype(np.float64)
    logit = np.asarray(logits, dtype=np.float64)[mask]
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -60.0, 60.0)))
    pos = max(float(y.mean()), 1e-3)
    alpha = 1.0 - pos
    pt = np.where(y > 0.5, prob, 1.0 - prob)
    alpha_t = np.where(y > 0.5, alpha, 1.0 - alpha)
    bce = -np.log(np.clip(pt, 1e-6, 1.0))
    focal = float(np.mean(alpha_t * (1.0 - pt) ** focal_gamma * bce))
    err = (
        np.asarray(weights, dtype=np.float64)[mask]
        - np.asarray(A, dtype=np.float64)[mask]
    )
    abs_err = np.abs(err)
    huber = np.where(
        abs_err <= huber_delta,
        0.5 * err**2,
        huber_delta * (abs_err - 0.5 * huber_delta),
    )
    edge_w = np.where(y > 0.5, 1.0, 0.25)
    huber_term = float(np.mean(edge_w * huber))
    l1 = float(np.mean(np.abs(np.asarray(weights, dtype=np.float64)[mask])))
    return focal + huber_term + l1_lambda * l1


def _mlx_loss(
    mx: Any,
    logits: Any,
    weights: Any,
    A: Any,
    focal_gamma: float,
    huber_delta: float,
    l1_lambda: float,
) -> Any:
    n = A.shape[0]
    mask = 1.0 - mx.eye(n)
    y = (mx.abs(A) > 0).astype(mx.float32) * mask
    prob = mx.sigmoid(logits)
    pos = mx.maximum(mx.sum(y) / mx.maximum(mx.sum(mask), 1.0), 1e-3)
    alpha = 1.0 - pos
    pt = y * prob + (1.0 - y) * (1.0 - prob)
    alpha_t = y * alpha + (1.0 - y) * (1.0 - alpha)
    bce = -mx.log(mx.clip(pt, 1e-6, 1.0))
    focal = mx.sum(mask * alpha_t * ((1.0 - pt) ** focal_gamma) * bce) / mx.maximum(
        mx.sum(mask), 1.0
    )
    err = (weights - A) * mask
    abs_err = mx.abs(err)
    quadratic = mx.minimum(abs_err, huber_delta)
    huber = 0.5 * quadratic**2 + huber_delta * (abs_err - quadratic)
    edge_w = mx.where(y > 0.5, 1.0, 0.25) * mask
    huber_term = mx.sum(edge_w * huber) / mx.maximum(mx.sum(mask), 1.0)
    l1 = mx.sum(mx.abs(weights) * mask) / mx.maximum(mx.sum(mask), 1.0)
    return focal + huber_term + l1_lambda * l1


def _predict_scores(model: Any, example: SyntheticExample, mx: Any) -> np.ndarray:
    feats = build_grn_features(example.X, example.y)
    logits, weights = model(
        mx.array(feats.pair.astype(np.float32)),
        mx.array(feats.node.astype(np.float32)),
    )
    mx.eval(logits, weights)
    probs = 1.0 / (1.0 + np.exp(-np.clip(np.array(logits), -60.0, 60.0)))
    scores = probs * np.array(weights)
    np.fill_diagonal(scores, 0.0)
    return np.asarray(scores, dtype=np.float64)


def validate_synthetic(
    model: Any,
    n_examples: int = 4,
    seed: int = 10_000,
) -> dict[str, float]:
    """AUROC/AUPR on fresh synthetic ``SNR_L=0.01`` validation networks."""
    mx, _, _ = _require_mlx()
    rng_mode: TrainMode = "bulk"
    sampler = SyntheticCurriculum(mode=rng_mode, seed=seed, curriculum=False)
    aurocs: list[float] = []
    auprs: list[float] = []
    for _ in range(n_examples):
        example = sampler.sample(validation=True)
        scores = _predict_scores(model, example, mx)
        metrics = evaluate(example.A, scores)
        aurocs.append(metrics.auroc)
        auprs.append(metrics.aupr)
    return {
        "val_auroc": float(np.mean(aurocs)),
        "val_aupr": float(np.mean(auprs)),
    }


def train_one_step(
    model: Any,
    optimizer: Any,
    example: SyntheticExample,
    *,
    max_grad_norm: float = 1.0,
    focal_gamma: float = 2.0,
    huber_delta: float = 1.0,
    l1_lambda: float = 1e-4,
) -> float:
    """Run a single AdamW step and return the scalar loss."""
    mx, nn, optim = _require_mlx()
    feats = build_grn_features(example.X, example.y)
    pair = mx.array(feats.pair.astype(np.float32))
    node = mx.array(feats.node.astype(np.float32))
    target = mx.array(example.A.astype(np.float32))

    def loss_fn(mdl: Any) -> Any:
        logits, weights = mdl(pair, node)
        return _mlx_loss(
            mx, logits, weights, target, focal_gamma, huber_delta, l1_lambda
        )

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    loss, grads = loss_and_grad(model)
    grads, _ = optim.clip_grad_norm(grads, max_grad_norm)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state, loss)
    return float(loss)


def train_grn(
    *,
    mode: TrainMode = "mixed",
    steps: int = 2000,
    checkpoint_dir: str | Path = "checkpoints/neural_grn",
    seed: int = 0,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    val_every: int = 100,
    d_model: int = 48,
    n_layers: int = 3,
    n_heads: int = 4,
    curriculum: bool = True,
    max_grad_norm: float = 1.0,
) -> Path:
    """Train ``NeuralGRNModel`` on the synthetic curriculum and save a checkpoint."""
    mx, _, optim = _require_mlx()
    mx.random.seed(seed)
    config: dict[str, Any] = default_model_config(
        d_model=d_model, n_layers=n_layers, n_heads=n_heads
    )
    config.update(
        {
            "mode": mode,
            "steps": steps,
            "seed": seed,
            "lr": lr,
            "weight_decay": weight_decay,
        }
    )
    model = NeuralGRNModel(
        c_pair=int(config["c_pair"]),
        c_node=int(config["c_node"]),
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
    )
    mx.eval(model.parameters())
    schedule = optim.cosine_decay(lr, max(steps, 1), end=lr * 0.05)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=weight_decay)
    sampler = SyntheticCurriculum(mode=mode, seed=seed, curriculum=curriculum)
    out = Path(checkpoint_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    last_loss = 0.0
    best_val_auroc = float("-inf")
    checkpoint_saved = False

    def _checkpoint_exists() -> bool:
        return (out / "weights.safetensors").exists() and (out / "config.json").exists()

    def _save_checkpoint(metrics: dict[str, Any] | None = None) -> None:
        nonlocal checkpoint_saved
        save_neural_grn_checkpoint(model, out, config, metrics=metrics)
        checkpoint_saved = True

    try:
        for step in range(1, steps + 1):
            example = sampler.sample()
            last_loss = train_one_step(
                model, optimizer, example, max_grad_norm=max_grad_norm
            )
            record: dict[str, Any] = {
                "step": step,
                "loss": last_loss,
                "n_nodes": example.n_nodes,
                "topology": example.topology,
                "iaa": example.iaa,
                "snr_l": example.snr_l,
                "mode": example.mode,
            }
            if val_every > 0 and (step % val_every == 0 or step == steps):
                record.update(
                    validate_synthetic(model, n_examples=4, seed=seed + 17_000 + step)
                )
                val_auroc = float(record["val_auroc"])
                if val_auroc >= best_val_auroc or not checkpoint_saved:
                    best_val_auroc = max(best_val_auroc, val_auroc)
                    _save_checkpoint()
                print(
                    f"step {step}/{steps}  loss={last_loss:.4f}  "
                    f"val_auroc={record['val_auroc']:.3f}  val_aupr={record['val_aupr']:.3f}"
                )
            elif step == 1 or step % 20 == 0:
                print(f"step {step}/{steps}  loss={last_loss:.4f}")
            with metrics_path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
    finally:
        if not checkpoint_saved or not _checkpoint_exists():
            _save_checkpoint()

    # Keep the best-validation weights. Only record the final loss; do not
    # overwrite ``weights.safetensors`` with the last training step.
    with metrics_path.open("a") as handle:
        handle.write(
            json.dumps({"final_loss": last_loss, "steps": steps, "best": True}) + "\n"
        )
    return out


def _match_network(dataset_name: str, networks: list[Any]) -> Any:
    by_name = {net.name: net for net in networks}
    if dataset_name in by_name:
        return by_name[dataset_name]
    for net in networks:
        if net.name and net.name in dataset_name:
            return net
    raise KeyError(f"no held-out network matching {dataset_name!r}")


def _fit_baseline(name: str, Y: np.ndarray, P: np.ndarray) -> np.ndarray:
    method = get_method(name)()
    X = np.asarray(Y, dtype=float).T
    y = np.asarray(P, dtype=float).T
    if name in {
        "lsco",
        "lasso",
        "elastic_net",
        "ridge",
        "lasso_cv",
        "ensemble",
        "neural_grn",
        "avici_grn",
    }:
        result = method.fit(X, y)
    else:
        result = method.fit(X)
    return np.asarray(result.adjacency_matrix, dtype=float)


def evaluate_heldout(
    *,
    checkpoint: str | Path,
    methods: list[str],
    sizes: list[str],
    snr: str = "SNR10",
    datasets_root: str | Path | None = None,
    networks_root: str | Path | None = None,
    cache_dir: str | Path = ".gs_cache",
    allow_download: bool = False,
    max_datasets: int | None = None,
) -> list[dict[str, Any]]:
    """Zero-shot held-out evaluation. Training data never enter this path."""
    loader = GsBenchmarkLoader(
        datasets_root=datasets_root,
        networks_root=networks_root,
        cache_dir=cache_dir,
        allow_download=allow_download,
    )
    rows: list[dict[str, Any]] = []
    neural: NeuralGRNMethod | None = None
    if "neural_grn" in methods:
        neural = NeuralGRNMethod(checkpoint=checkpoint)

    for size in sizes:
        datasets = loader.load_datasets(size=size, snr=snr)
        networks = loader.load_networks(size=size)
        if max_datasets is not None:
            datasets = datasets[:max_datasets]
        if not datasets:
            raise FileNotFoundError(
                f"no held-out datasets for size={size} snr={snr}. "
                "Pass local roots or --allow-download."
            )
        for ds_idx, dataset in enumerate(datasets):
            if not dataset.held_out:
                raise ValueError("eval-grn requires held-out datasets")
            network = _match_network(dataset.network_name, networks)
            for method_name in methods:
                if method_name == "neural_grn":
                    assert neural is not None
                    pred = neural.fit(dataset.Y.T, dataset.P.T).adjacency_matrix
                else:
                    pred = _fit_baseline(method_name, dataset.Y, dataset.P)
                metrics: MetricsResult = evaluate(network.A, pred)
                rows.append(
                    {
                        "method": method_name,
                        "size": size,
                        "snr": snr,
                        "dataset": dataset.name,
                        "dataset_idx": ds_idx,
                        "auroc": metrics.auroc,
                        "aupr": metrics.aupr,
                        "f1": metrics.f1,
                        "mcc": metrics.mcc,
                    }
                )
    return rows


def format_summary_table(rows: list[dict[str, Any]]) -> str:
    """Mean AUROC/AUPR/F1/MCC per method."""
    methods = []
    for row in rows:
        if row["method"] not in methods:
            methods.append(row["method"])
    header = f"{'method':<14} {'AUROC':>8} {'AUPR':>8} {'F1':>8} {'MCC':>8} {'n':>5}"
    lines = [header, "-" * len(header)]
    for method in methods:
        sub = [r for r in rows if r["method"] == method]
        lines.append(
            f"{method:<14} "
            f"{np.mean([r['auroc'] for r in sub]):8.3f} "
            f"{np.mean([r['aupr'] for r in sub]):8.3f} "
            f"{np.mean([r['f1'] for r in sub]):8.3f} "
            f"{np.mean([r['mcc'] for r in sub]):8.3f} "
            f"{len(sub):5d}"
        )
    return "\n".join(lines)


def write_eval_outputs(
    rows: list[dict[str, Any]],
    json_path: str | Path | None,
    markdown_path: str | Path | None,
) -> None:
    if json_path is not None:
        Path(json_path).write_text(json.dumps(rows, indent=2) + "\n")
    if markdown_path is not None:
        methods = []
        for row in rows:
            if row["method"] not in methods:
                methods.append(row["method"])
        lines = [
            "| method | AUROC | AUPR | F1 | MCC | n |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for method in methods:
            sub = [r for r in rows if r["method"] == method]
            lines.append(
                "| {method} | {auroc:.3f} | {aupr:.3f} | {f1:.3f} | {mcc:.3f} | {n} |".format(
                    method=method,
                    auroc=float(np.mean([r["auroc"] for r in sub])),
                    aupr=float(np.mean([r["aupr"] for r in sub])),
                    f1=float(np.mean([r["f1"] for r in sub])),
                    mcc=float(np.mean([r["mcc"] for r in sub])),
                    n=len(sub),
                )
            )
        Path(markdown_path).write_text("\n".join(lines) + "\n")


def build_train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train-grn",
        description="Train the MLX neural GRN refiner on synthetic GeneSPIDER / scdata.",
    )
    parser.add_argument(
        "--mode", choices=["bulk", "single-cell", "mixed"], default="mixed"
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--checkpoint-dir", default="checkpoints/neural_grn")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--val-every", type=int, default=100)
    parser.add_argument("--d-model", type=int, default=48)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    return parser


def build_eval_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval-grn",
        description="Zero-shot evaluate a neural_grn checkpoint on held-out gs-datasets.",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["neural_grn", "lsco", "lasso", "elastic_net"],
    )
    parser.add_argument("--sizes", nargs="+", default=["N10", "N50", "N100"])
    parser.add_argument("--snr", default="SNR10")
    parser.add_argument("--datasets-root", default=None)
    parser.add_argument("--networks-root", default=None)
    parser.add_argument("--cache-dir", default=".gs_cache")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--max-datasets", type=int, default=None)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--markdown-out", default=None)
    parser.add_argument(
        "--include-slow",
        action="store_true",
        help="Also evaluate clr and genie3.",
    )
    return parser


def train_main(argv: list[str] | None = None) -> None:
    args = build_train_parser().parse_args(argv)
    train_grn(
        mode=args.mode,
        steps=args.steps,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_every=args.val_every,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        curriculum=not args.no_curriculum,
        max_grad_norm=args.max_grad_norm,
    )


def eval_main(argv: list[str] | None = None) -> None:
    import sparselink.methods  # noqa: F401

    args = build_eval_parser().parse_args(argv)
    methods = list(args.methods)
    if args.include_slow:
        for extra in ("clr", "genie3"):
            if extra not in methods:
                methods.append(extra)
    rows = evaluate_heldout(
        checkpoint=args.checkpoint,
        methods=methods,
        sizes=list(args.sizes),
        snr=args.snr,
        datasets_root=args.datasets_root,
        networks_root=args.networks_root,
        cache_dir=args.cache_dir,
        allow_download=args.allow_download,
        max_datasets=args.max_datasets,
    )
    print(format_summary_table(rows))
    write_eval_outputs(rows, args.json_out, args.markdown_out)


if __name__ == "__main__":
    train_main()
