"""Training loop for AVICI-style 2D alternating-attention GRN transformer on MLX."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from sparselink.avici_grn.checkpoint import save_avici_grn_checkpoint
from sparselink.avici_grn.config import AviciGRNConfig
from sparselink.avici_grn.data import (
    AsyncSyntheticStream,
    GRNExample,
    build_fixed_validation_set,
    build_fixed_validation_set_v2,
    build_fixed_validation_set_v3,
)
from sparselink.avici_grn.losses import avici_grn_loss
from sparselink.avici_grn.model import HAS_MLX, AviciGRNModel, count_parameters

__all__ = [
    "cosine_lr",
    "evaluate_validation",
    "format_val_line",
    "build_train_parser",
    "train_avici_grn",
    "train_main",
]

_MLX_IMPORT_ERROR = (
    "train-avici-grn requires MLX. Install with: pip install sparselink[mlx]"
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


def evaluate_validation(
    model: Any,
    val_examples: list[GRNExample],
) -> dict[str, Any]:
    """Compute AUROC/AUPR macro-averaged across regimes, per regime, and per size."""
    mx, _, _, _ = _require_mlx()
    per_regime: dict[str, list[tuple[float, float]]] = {}
    per_size: dict[str, list[tuple[float, float]]] = {}
    all_w_auroc: list[float] = []
    all_w_aupr: list[float] = []

    for ex in val_examples:
        x_mx = mx.array(ex.feats)
        logits, weights = model(x_mx)
        mx.eval(logits, weights)
        logits_np = np.array(logits, dtype=np.float64)
        weights_np = np.array(weights, dtype=np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0)))

        n = ex.n_nodes
        mask = ~np.eye(n, dtype=bool)
        y_true = (np.abs(ex.A[mask]) > 0.0).astype(np.int32)
        scores_prob = probs[mask]
        scores_pw = np.abs(probs[mask] * weights_np[mask])

        try:
            auroc = float(roc_auc_score(y_true, scores_prob))
        except ValueError:
            auroc = 0.5
        try:
            aupr = float(average_precision_score(y_true, scores_prob))
        except ValueError:
            aupr = 0.0
        try:
            w_auroc = float(roc_auc_score(y_true, scores_pw))
        except ValueError:
            w_auroc = 0.5
        try:
            w_aupr = float(average_precision_score(y_true, scores_pw))
        except ValueError:
            w_aupr = 0.0

        all_w_auroc.append(w_auroc)
        all_w_aupr.append(w_aupr)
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
    combo = 0.5 * (mean_auroc + mean_aupr)

    out: dict[str, Any] = {
        "mean_auroc": mean_auroc,
        "mean_aupr": mean_aupr,
        "combo": combo,
        "pw_mean_auroc": float(np.mean(all_w_auroc)) if all_w_auroc else 0.5,
        "pw_mean_aupr": float(np.mean(all_w_aupr)) if all_w_aupr else 0.0,
        "per_regime": regime_summary,
        "per_size": size_summary,
    }
    gs_regs = [v for k, v in regime_summary.items() if k.startswith("gs_")]
    hill_regs = [v for k, v in regime_summary.items() if k.startswith("hill_")]
    if gs_regs:
        out["gs_auroc"] = float(np.mean([v["auroc"] for v in gs_regs]))
        out["gs_aupr"] = float(np.mean([v["aupr"] for v in gs_regs]))
    if hill_regs:
        out["hill_auroc"] = float(np.mean([v["auroc"] for v in hill_regs]))
        out["hill_aupr"] = float(np.mean([v["aupr"] for v in hill_regs]))
    return out


def format_val_line(
    step: int,
    val: dict[str, Any],
    val_time: float,
    tags: list[str] | None = None,
) -> str:
    """Format a validation log line, including v2 multi-regime metrics when present."""
    tag_str = f" [{' '.join(tags)}]" if tags else ""
    per_regime = val["per_regime"]
    if "gs_auroc" in val and "hill_auroc" in val:
        needed = (
            "hill_mf_no_p",
            "hill_kokd_with_p",
            "hill_kokd_no_p",
            "hill_sc_no_p",
            "gs_bulk_with_p",
            "gs_bulk_no_p",
            "gs_sc_with_p",
            "gs_sc_no_p",
        )
        if all(k in per_regime for k in needed):
            reg_str = (
                f"GS={val['gs_auroc']:.3f}/{val['gs_aupr']:.3f} "
                f"HILL={val['hill_auroc']:.3f}/{val['hill_aupr']:.3f} "
                f"(mf={per_regime['hill_mf_no_p']['aupr']:.3f} "
                f"kokdP={per_regime['hill_kokd_with_p']['aupr']:.3f} "
                f"kokd0={per_regime['hill_kokd_no_p']['aupr']:.3f} "
                f"hsc={per_regime['hill_sc_no_p']['aupr']:.3f}"
                + (
                    f" htraj={per_regime['hill_sc_traj_no_p']['auroc']:.3f}/"
                    f"{per_regime['hill_sc_traj_no_p']['aupr']:.3f}"
                    if "hill_sc_traj_no_p" in per_regime
                    else ""
                )
                + " | "
                f"gsbP={per_regime['gs_bulk_with_p']['aupr']:.3f} "
                f"gsb0={per_regime['gs_bulk_no_p']['aupr']:.3f} "
                f"gssP={per_regime['gs_sc_with_p']['aupr']:.3f} "
                f"gss0={per_regime['gs_sc_no_p']['aupr']:.3f})"
            )
        else:
            reg_str = " ".join(f"{k}={v['aupr']:.3f}" for k, v in per_regime.items())
            reg_str = f"({reg_str})"
    else:
        reg_str = " ".join(f"{k}={v['aupr']:.3f}" for k, v in per_regime.items())
        reg_str = f"({reg_str})"
    size_str = " ".join(f"{k}={v['aupr']:.3f}" for k, v in val["per_size"].items())
    return (
        f"[val step={step:5d}] combo={val['combo']:.4f} auroc={val['mean_auroc']:.4f} "
        f"aupr={val['mean_aupr']:.4f} {reg_str} ({size_str}) val_t={val_time:.1f}s{tag_str}"
    )


def _tree_add(mx_utils: Any, a: Any, b: Any) -> Any:
    return mx_utils.tree_map(lambda x, y: x + y, a, b)


def _tree_scale(mx_utils: Any, a: Any, s: float) -> Any:
    return mx_utils.tree_map(lambda x: x * s, a)


def train_avici_grn(
    *,
    out_dir: str | Path,
    steps: int = 8000,
    grad_accum: int = 4,
    lr: float = 3e-4,
    min_lr: float = 1e-5,
    warmup_steps: int = 200,
    weight_decay: float = 1e-2,
    grad_clip: float = 1.0,
    val_every: int = 250,
    log_every: int = 20,
    dtype: str = "bfloat16",
    d_model: int = 256,
    n_layers: int = 6,
    n_heads: int = 8,
    d_ff: int = 688,
    seed: int = 42,
    val_seed: int = 20261225,
    num_workers: int = 4,
    val_examples: list[GRNExample] | None = None,
    data_mix: str = "v1",
    init_from: str | Path | None = None,
    feature_transform: str = "none",
) -> Path:
    """Train AviciGRNModel and write best_auroc / best_combo / latest checkpoints."""
    if data_mix not in {"v1", "v2", "v3"}:
        raise ValueError("data_mix must be 'v1', 'v2', or 'v3'")
    if feature_transform not in {"none", "qnorm"}:
        raise ValueError("feature_transform must be 'none' or 'qnorm'")
    mx, nn, optim, mx_utils = _require_mlx()
    out_path = Path(out_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)
    metrics_path = out_path / "metrics.jsonl"
    val_metrics_path = out_path / "val_metrics.jsonl"

    mx.random.seed(seed)
    config = AviciGRNConfig(
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        n_layers=n_layers,
        compute_dtype=dtype,
    )
    model = AviciGRNModel(config)
    mx.eval(model.parameters())
    if init_from is not None:
        init_dir = Path(init_from).expanduser()
        weights_file = (
            init_dir
            if init_dir.suffix == ".safetensors"
            else init_dir / "weights.safetensors"
        )
        if not weights_file.exists():
            raise FileNotFoundError(f"Warm-start weights not found: {weights_file}")
        model.load_weights(str(weights_file))
        mx.eval(model.parameters())
        print(f"[init] Warm-started model weights from {weights_file}", flush=True)
    n_params = count_parameters(model)

    print(
        f"[init] AviciGRNModel params={n_params:,} ({n_params / 1e6:.2f}M) "
        f"d_model={config.d_model} n_layers={config.n_layers} n_heads={config.n_heads} "
        f"d_ff={config.d_ff} dtype={config.compute_dtype} data_mix={data_mix}",
        flush=True,
    )
    (out_path / "run_config.json").write_text(
        json.dumps(
            {
                "model_config": config.to_dict(),
                "n_params": n_params,
                "steps": steps,
                "seed": seed,
                "data_mix": data_mix,
                "feature_transform": feature_transform,
                "init_from": None if init_from is None else str(init_from),
            },
            indent=2,
        )
    )

    if val_examples is None:
        print(
            f"[init] Building fixed synthetic validation set (data_mix={data_mix})...",
            flush=True,
        )
        t_val_build = time.perf_counter()
        if data_mix == "v3":
            val_examples = build_fixed_validation_set_v3(seed=val_seed)
        elif data_mix == "v2":
            val_examples = build_fixed_validation_set_v2(seed=val_seed)
        else:
            val_examples = build_fixed_validation_set(seed=val_seed)
        print(
            f"[init] Validation set ready ({len(val_examples)} examples) in "
            f"{time.perf_counter() - t_val_build:.1f}s",
            flush=True,
        )

    stream = AsyncSyntheticStream(
        seed=seed + 1000,
        num_workers=num_workers,
        queue_size=64,
        data_mix=data_mix,
        feature_transform=feature_transform,
    )

    optimizer = optim.AdamW(
        learning_rate=lr,
        betas=[0.9, 0.95],
        weight_decay=weight_decay,
    )

    def loss_fn(mdl: Any, x: Any, A: Any) -> tuple[Any, dict[str, Any]]:
        logits, weights = mdl(x)
        return avici_grn_loss(logits, weights, A)

    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

    best_combo = -1.0
    best_auroc = -1.0
    best_aupr = -1.0
    skipped_steps = 0

    t0_val = time.perf_counter()
    val0 = evaluate_validation(model, val_examples)
    val0_rec = {
        "step": 0,
        "elapsed_s": 0.0,
        "val_time_s": round(time.perf_counter() - t0_val, 2),
        **val0,
    }
    with val_metrics_path.open("a") as f:
        f.write(json.dumps(val0_rec) + "\n")
    print(format_val_line(0, val0, float(val0_rec["val_time_s"])), flush=True)

    t_start = time.perf_counter()
    win_loss: list[float] = []
    win_focal: list[float] = []
    win_rauroc: list[float] = []
    win_raupr: list[float] = []
    win_huber: list[float] = []
    win_gnorm: list[float] = []
    win_step_ms: list[float] = []
    win_wait_ms: list[float] = []

    try:
        for step in range(1, steps + 1):
            t_step0 = time.perf_counter()
            cur_lr = cosine_lr(step - 1, steps, lr, min_lr, warmup_steps)
            optimizer.learning_rate = cur_lr

            accum_grads = None
            step_loss = 0.0
            step_focal = 0.0
            step_rauroc = 0.0
            step_raupr = 0.0
            step_huber = 0.0
            wait_ms = 0.0
            bad_micro = False

            for _ in range(grad_accum):
                tw0 = time.perf_counter()
                ex = stream.next()
                wait_ms += (time.perf_counter() - tw0) * 1000.0

                x_mx = mx.array(ex.feats)
                A_mx = mx.array(ex.A)
                (loss, parts), grads = loss_and_grad_fn(model, x_mx, A_mx)
                mx.eval(loss, parts, grads)

                loss_val = float(loss.item())
                if not math.isfinite(loss_val):
                    bad_micro = True
                    break

                step_loss += loss_val
                step_focal += float(parts["focal"].item())
                step_rauroc += float(parts["rank_auroc"].item())
                step_raupr += float(parts["rank_aupr"].item())
                step_huber += float(parts["huber"].item())

                if accum_grads is None:
                    accum_grads = grads
                else:
                    accum_grads = _tree_add(mx_utils, accum_grads, grads)
                    mx.eval(accum_grads)

            if bad_micro or accum_grads is None:
                skipped_steps += 1
                print(
                    f"[warn step={step}] non-finite micro-batch loss; "
                    f"skipping step (total skipped={skipped_steps})",
                    flush=True,
                )
                continue

            inv_accum = 1.0 / float(grad_accum)
            avg_grads = _tree_scale(mx_utils, accum_grads, inv_accum)
            clipped_grads, total_norm = optim.clip_grad_norm(
                avg_grads, max_norm=grad_clip
            )
            mx.eval(total_norm)
            gnorm = float(total_norm.item())

            if not math.isfinite(gnorm):
                skipped_steps += 1
                print(
                    f"[warn step={step}] non-finite grad norm; "
                    f"skipping step (total skipped={skipped_steps})",
                    flush=True,
                )
                continue

            optimizer.update(model, clipped_grads)
            mx.eval(model.parameters(), optimizer.state)

            step_ms = (time.perf_counter() - t_step0) * 1000.0
            win_loss.append(step_loss * inv_accum)
            win_focal.append(step_focal * inv_accum)
            win_rauroc.append(step_rauroc * inv_accum)
            win_raupr.append(step_raupr * inv_accum)
            win_huber.append(step_huber * inv_accum)
            win_gnorm.append(gnorm)
            win_step_ms.append(step_ms)
            win_wait_ms.append(wait_ms)

            if step % log_every == 0 or step == 1:
                elapsed = time.perf_counter() - t_start
                rec = {
                    "step": step,
                    "elapsed_s": round(elapsed, 1),
                    "lr": cur_lr,
                    "loss": float(np.mean(win_loss)),
                    "focal": float(np.mean(win_focal)),
                    "rank_auroc": float(np.mean(win_rauroc)),
                    "rank_aupr": float(np.mean(win_raupr)),
                    "huber": float(np.mean(win_huber)),
                    "grad_norm": float(np.mean(win_gnorm)),
                    "step_ms": float(np.mean(win_step_ms)),
                    "data_wait_ms": float(np.mean(win_wait_ms)),
                    "qsize": stream.queue.qsize(),
                    "skipped": skipped_steps,
                }
                with metrics_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(
                    f"[step {step:5d}/{steps}] loss={rec['loss']:.4f} "
                    f"gnorm={rec['grad_norm']:.2f} lr={cur_lr:.2e} "
                    f"{rec['step_ms']:.0f}ms/step",
                    flush=True,
                )
                win_loss.clear()
                win_focal.clear()
                win_rauroc.clear()
                win_raupr.clear()
                win_huber.clear()
                win_gnorm.clear()
                win_step_ms.clear()
                win_wait_ms.clear()

            if val_every > 0 and (step % val_every == 0 or step == steps):
                tv0 = time.perf_counter()
                val = evaluate_validation(model, val_examples)
                val_time = time.perf_counter() - tv0
                elapsed = time.perf_counter() - t_start
                val_rec = {
                    "step": step,
                    "elapsed_s": round(elapsed, 1),
                    "val_time_s": round(val_time, 2),
                    **val,
                }
                with val_metrics_path.open("a") as f:
                    f.write(json.dumps(val_rec) + "\n")

                meta = {
                    "step": step,
                    "elapsed_s": round(elapsed, 1),
                    "mean_auroc": val["mean_auroc"],
                    "mean_aupr": val["mean_aupr"],
                    "combo": val["combo"],
                    "per_regime": val["per_regime"],
                    "per_size": val["per_size"],
                }
                save_avici_grn_checkpoint(model, out_path / "latest", config, meta)
                tags: list[str] = []
                if val["combo"] > best_combo:
                    best_combo = val["combo"]
                    save_avici_grn_checkpoint(
                        model, out_path / "best_combo", config, meta
                    )
                    tags.append("BEST_COMBO")
                if val["mean_auroc"] > best_auroc:
                    best_auroc = val["mean_auroc"]
                    save_avici_grn_checkpoint(
                        model, out_path / "best_auroc", config, meta
                    )
                    tags.append("BEST_AUROC")
                if val["mean_aupr"] > best_aupr:
                    best_aupr = val["mean_aupr"]
                    save_avici_grn_checkpoint(
                        model, out_path / "best_aupr", config, meta
                    )
                    tags.append("BEST_AUPR")

                print(format_val_line(step, val, val_time, tags), flush=True)
    finally:
        stream.close()

    if not (out_path / "latest" / "weights.safetensors").exists():
        save_avici_grn_checkpoint(
            model,
            out_path / "latest",
            config,
            {"step": steps, "skipped": skipped_steps},
        )

    print(
        f"[done] Training finished: steps={steps} best_combo={best_combo:.4f} "
        f"best_auroc={best_auroc:.4f} best_aupr={best_aupr:.4f} skipped={skipped_steps}",
        flush=True,
    )
    return out_path


def build_train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train-avici-grn",
        description="Train AVICI-style 2D GRN transformer on MLX",
    )
    parser.add_argument("--out-dir", "--checkpoint-dir", dest="out_dir", required=True)
    parser.add_argument("--steps", type=int, default=8000, help="Total optimizer steps")
    parser.add_argument(
        "--grad-accum", type=int, default=4, help="Networks per optimizer step"
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument(
        "--dtype", type=str, default="bfloat16", choices=["bfloat16", "float32"]
    )
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=688)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-seed", type=int, default=20261225)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--data-mix", type=str, default="v1", choices=["v1", "v2", "v3"]
    )
    parser.add_argument(
        "--feature-transform",
        type=str,
        default="none",
        choices=["none", "qnorm"],
        help="Optional input transform. qnorm applies a per-gene inverse-normal map.",
    )
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Checkpoint directory to warm-start weights from",
    )
    return parser


def train_main(argv: list[str] | None = None) -> None:
    args = build_train_parser().parse_args(argv)
    train_avici_grn(
        out_dir=args.out_dir,
        steps=args.steps,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        val_every=args.val_every,
        log_every=args.log_every,
        dtype=args.dtype,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        seed=args.seed,
        val_seed=args.val_seed,
        num_workers=args.num_workers,
        data_mix=args.data_mix,
        init_from=args.init_from,
        feature_transform=args.feature_transform,
    )


if __name__ == "__main__":
    train_main()
