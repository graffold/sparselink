"""Training loop for PairwiseGRNModel in MLX.

Trains strictly on synthetic simulators. Checkpoint selection uses only the
synthetic validation set and never reads BEELINE, DREAM4, or held-out GeneSPIDER.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from sparselink.avici_grn.losses import avici_grn_loss
from sparselink.avici_grn.pairwise_data import (
    AsyncPairwiseStream,
    PairwiseExample,
    build_pairwise_val_set,
)
from sparselink.avici_grn.pairwise_model import (
    HAS_MLX,
    PairwiseGRNConfig,
    PairwiseGRNModel,
    count_parameters,
)

__all__ = ["build_train_parser", "train_pairwise_grn", "train_main"]

_MLX_IMPORT_ERROR = (
    "train-pairwise-grn requires MLX. Install with: pip install sparselink[mlx]"
)


def _require_mlx() -> tuple[Any, Any, Any, Any]:
    if not HAS_MLX:
        raise ImportError(_MLX_IMPORT_ERROR)
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import mlx.utils as mx_utils

    return mx, nn, optim, mx_utils


def cosine_lr(
    step: int, total_steps: int, base_lr: float, min_lr: float, warmup_steps: int
) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def save_pairwise_checkpoint(
    model: Any,
    directory: str | Path,
    meta: dict[str, Any] | None = None,
) -> Path:
    mx, _, _, mx_utils = _require_mlx()
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    weights = dict(mx_utils.tree_flatten(model.parameters()))
    mx.save_safetensors(str(out / "weights.safetensors"), weights)
    (out / "config.json").write_text(json.dumps(model.config.to_dict(), indent=2))
    if meta is not None:
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return out


def evaluate_validation(
    model: Any, val_examples: list[PairwiseExample]
) -> dict[str, Any]:
    mx, _, _, _ = _require_mlx()
    per_regime: dict[str, list[tuple[float, float]]] = {}
    per_size: dict[str, list[tuple[float, float]]] = {}
    for ex in val_examples:
        logits, _weights = model(mx.array(ex.E))
        mx.eval(logits)
        probs = 1.0 / (1.0 + np.exp(-np.clip(np.array(logits), -30.0, 30.0)))
        n = ex.n_nodes
        mask = ~np.eye(n, dtype=bool)
        y_true = (np.abs(ex.A[mask]) > 0.0).astype(np.int32)
        scores = probs[mask]
        try:
            auroc = float(roc_auc_score(y_true, scores))
        except ValueError:
            auroc = 0.5
        try:
            aupr = float(average_precision_score(y_true, scores))
        except ValueError:
            aupr = 0.0
        per_regime.setdefault(ex.regime, []).append((auroc, aupr))
        per_size.setdefault(f"N{n}", []).append((auroc, aupr))
    regime_summary = {
        k: {
            "auroc": float(np.mean([p[0] for p in v])),
            "aupr": float(np.mean([p[1] for p in v])),
        }
        for k, v in sorted(per_regime.items())
    }
    size_summary = {
        k: {
            "auroc": float(np.mean([p[0] for p in v])),
            "aupr": float(np.mean([p[1] for p in v])),
        }
        for k, v in sorted(per_size.items())
    }
    mean_auroc = (
        float(np.mean([v["auroc"] for v in regime_summary.values()]))
        if regime_summary
        else 0.5
    )
    mean_aupr = (
        float(np.mean([v["aupr"] for v in regime_summary.values()]))
        if regime_summary
        else 0.0
    )
    return {
        "mean_auroc": mean_auroc,
        "mean_aupr": mean_aupr,
        "combo": 0.5 * (mean_auroc + mean_aupr),
        "per_regime": regime_summary,
        "per_size": size_summary,
    }


def train_pairwise_grn(
    *,
    out_dir: str | Path,
    steps: int = 3000,
    accum: int = 4,
    lr: float = 1e-3,
    min_lr: float = 3e-5,
    warmup: int = 150,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    val_every: int = 200,
    log_every: int = 25,
    seed: int = 20261227,
    d_model: int = 96,
    n_layers: int = 6,
    n_heads: int = 4,
    d_tri: int = 48,
    workers: int = 6,
    feature_set: str = "pairwise18",
    val_examples: list[PairwiseExample] | None = None,
) -> Path:
    mx, nn, optim, mx_utils = _require_mlx()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    mx.random.seed(seed)
    in_dim = 29 if feature_set == "spike29" else 18
    cfg = PairwiseGRNConfig(
        in_dim=in_dim,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_tri=d_tri,
    )
    model = PairwiseGRNModel(cfg)
    mx.eval(model.parameters())
    n_params = count_parameters(model)
    print(
        f"[init] PairwiseGRNModel params={n_params:,} cfg={cfg.to_dict()}", flush=True
    )
    if val_examples is None:
        val_examples = build_pairwise_val_set(seed=20261226, feature_set=feature_set)
    stream = AsyncPairwiseStream(
        seed=seed, num_workers=workers, queue_size=128, feature_set=feature_set
    )
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=weight_decay)

    def loss_fn(mdl: Any, E_mx: Any, A_mx: Any) -> tuple[Any, dict[str, Any]]:
        logits, weights = mdl(E_mx)
        return avici_grn_loss(logits, weights, A_mx)

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)
    best_combo = -1.0
    best_auroc = -1.0
    skipped = 0
    try:
        for step in range(1, steps + 1):
            lr_now = cosine_lr(step - 1, steps, lr, min_lr, warmup)
            optimizer.learning_rate = lr_now
            acc_grads = None
            valid_micro = 0
            for _ in range(accum):
                ex = stream.next()
                (loss_val, _parts), grads = loss_and_grad_fn(
                    model, mx.array(ex.E), mx.array(ex.A)
                )
                mx.eval(loss_val, grads)
                if not math.isfinite(float(loss_val.item())):
                    skipped += 1
                    continue
                valid_micro += 1
                if acc_grads is None:
                    acc_grads = grads
                else:
                    acc_grads = mx_utils.tree_map(lambda a, b: a + b, acc_grads, grads)
            if valid_micro == 0 or acc_grads is None:
                continue
            inv_m = 1.0 / float(valid_micro)
            acc_grads = mx_utils.tree_map(lambda g: g * inv_m, acc_grads)
            acc_grads, grad_norm = optim.clip_grad_norm(acc_grads, max_norm=grad_clip)
            optimizer.update(model, acc_grads)
            mx.eval(model.parameters(), optimizer.state, grad_norm)
            if step % log_every == 0 or step == 1:
                print(f"[step {step:4d}/{steps}] lr={lr_now:.2e}", flush=True)
            if val_every > 0 and (step % val_every == 0 or step == steps):
                val = evaluate_validation(model, val_examples)
                row = {"step": step, **val}
                if val["combo"] > best_combo:
                    best_combo = val["combo"]
                    save_pairwise_checkpoint(model, out_path / "best_combo", row)
                if val["mean_auroc"] > best_auroc:
                    best_auroc = val["mean_auroc"]
                    save_pairwise_checkpoint(model, out_path / "best_auroc", row)
                print(
                    f"[val step {step:4d}] combo={val['combo']:.4f} "
                    f"auroc={val['mean_auroc']:.4f}",
                    flush=True,
                )
    finally:
        stream.close()
    if not (out_path / "best_combo" / "weights.safetensors").exists():
        save_pairwise_checkpoint(model, out_path / "best_combo", {"step": steps})
    print(
        f"[done] steps={steps} best_combo={best_combo:.4f} skipped={skipped}",
        flush=True,
    )
    return out_path


def build_train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="train-pairwise-grn")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup", type=int, default=150)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-tri", type=int, default=48)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--feature-set", choices=["pairwise18", "spike29"], default="pairwise18"
    )
    return parser


def train_main(argv: list[str] | None = None) -> None:
    args = build_train_parser().parse_args(argv)
    train_pairwise_grn(
        out_dir=args.out_dir,
        steps=args.steps,
        accum=args.accum,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup=args.warmup,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        val_every=args.val_every,
        log_every=args.log_every,
        seed=args.seed,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_tri=args.d_tri,
        workers=args.workers,
        feature_set=args.feature_set,
    )


if __name__ == "__main__":
    train_main()
