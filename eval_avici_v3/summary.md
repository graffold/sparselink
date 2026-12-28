# avici_grn_v3 Benchmark Evaluation Summary

Evaluated **avici_grn_v3** after the 2,500-step fine-tune. Scoring is `prob_signed`. GeneSPIDER single-cell scores use the `logfc` variant only (`n=200`).

- Checkpoints: `best_combo` at step 2,400 (sha256 `90881cb4363bf9bc818ac57e1ca93feff6855e119ffb210313170a3372dd9d80`); `best_auroc` at step 1,800 (sha256 `862c66948b12be370c21eed36c5d4cf5ccaa041868e703b83d25c61b1b66f2a7`).
- Initialized from `runs/avici_grn_v2_final/best_combo` (step 8,500).
- Verification: **0 errors, 0 NaNs** across 3,420 jsonl evaluations (3,200 GeneSPIDER, 60 DREAM4, 160 BEELINE full) and 480 BEELINE bagging rows.

Format below is AUROC / AUPR (AUPR ratio) unless noted as AUROC / AUPR.

## 1. BEELINE single-cell OOD (80 datasets, P=None)

### 1A. Full cells, M=2000, K=1

| Method | Synthetic (40) | Curated (40) | Overall (80) |
|---|---:|---:|---:|
| v3 best_combo | 0.674 / 0.413 (1.88x) | 0.618 / 0.472 (1.52x) | 0.646 / 0.442 (1.70x) |
| v3 best_auroc | 0.675 / 0.396 (1.78x) | 0.596 / 0.471 (1.53x) | 0.635 / 0.433 (1.65x) |
| v2 best_combo (step 5,300) | 0.709 / 0.453 (2.06x) | 0.560 / 0.443 (1.40x) | 0.635 / 0.448 (1.73x) |
| v2 best_auroc (step 5,100) | 0.707 / 0.434 (1.93x) | 0.553 / 0.428 (1.38x) | 0.630 / 0.431 (1.65x) |
| v2_final best_combo (step 8,500) | 0.687 / 0.470 (2.18x) | 0.562 / 0.444 (1.41x) | 0.624 / 0.457 (1.80x) |
| PIDC | 0.779 / 0.462 (2.04x) | 0.600 / 0.486 (1.62x) | 0.689 / 0.474 (1.83x) |
| PPCOR | 0.771 / 0.496 (2.30x) | 0.600 / 0.483 (1.60x) | 0.685 / 0.489 (1.95x) |
| GENIE3 | 0.729 / 0.424 (1.92x) | 0.613 / 0.508 (1.71x) | 0.671 / 0.466 (1.82x) |
| GRNBoost2 | 0.735 / 0.433 (1.97x) | 0.605 / 0.480 (1.59x) | 0.670 / 0.457 (1.78x) |

v3 `best_combo` full overall AUROC is up vs v2 step 5,300 (0.646 vs 0.635) and vs v2_final (0.646 vs 0.624). AUPR and AUPR ratio are slightly down vs v2 step 5,300 (0.442 / 1.70x vs 0.448 / 1.73x). The gain is on curated networks (0.618 vs 0.560); synthetic AUROC fell (0.674 vs 0.709). Full-cell v3 still trails PIDC, PPCOR, GENIE3, and GRNBoost2 on overall AUROC.

### 1B. Multi-crop cell bagging

| Method | Synthetic (40) | Curated (40) | Overall (80) |
|---|---:|---:|---:|
| v3 best_combo M=128, K=8 | 0.687 / 0.443 (2.11x) | 0.596 / 0.453 (1.47x) | 0.642 / 0.448 (1.79x) |
| v3 best_combo M=256, K=8 | 0.688 / 0.430 (2.03x) | 0.598 / 0.447 (1.44x) | 0.643 / 0.439 (1.73x) |
| v3 best_auroc M=128, K=8 | 0.702 / 0.468 (2.24x) | 0.601 / 0.461 (1.49x) | 0.652 / 0.464 (1.87x) |
| v3 best_auroc M=256, K=8 | 0.702 / 0.451 (2.13x) | 0.593 / 0.454 (1.47x) | 0.647 / 0.453 (1.80x) |
| v2 step 5,300 M=128, K=8 | 0.695 / 0.441 (2.04x) | 0.588 / 0.471 (1.55x) | 0.642 / 0.456 (1.80x) |
| v2 step 5,300 M=256, K=8 | 0.699 / 0.443 (2.04x) | 0.581 / 0.464 (1.52x) | 0.640 / 0.453 (1.78x) |
| v2_final step 8,500 M=128, K=8 | 0.690 / 0.462 (2.17x) | 0.585 / 0.474 (1.57x) | 0.637 / 0.468 (1.87x) |
| v2_final step 8,500 M=256, K=8 | 0.695 / 0.467 (2.17x) | 0.577 / 0.471 (1.56x) | 0.636 / 0.469 (1.87x) |

Best bagged v3 is `best_auroc` at M=128, K=8: overall 0.652 / 0.464 (1.87x).

## 2. DREAM4 bulk OOD (20 networks)

Mean AUROC / AUPR.

| Method | Size10 MF no P | Size100 MF no P | Size10 KO+KD no P | Size100 KO+KD no P | Size10 KO+KD with P | Size100 KO+KD with P |
|---|---:|---:|---:|---:|---:|---:|
| v3 best_combo | 0.661 / 0.358 | 0.779 / 0.240 | 0.831 / 0.590 | 0.895 / 0.446 | 0.861 / 0.668 | 0.914 / 0.506 |
| v3 best_auroc | 0.664 / 0.362 | 0.774 / 0.231 | 0.833 / 0.597 | 0.899 / 0.450 | 0.855 / 0.668 | 0.915 / 0.505 |
| v2 best_combo (step 5,300) | 0.639 / 0.312 | 0.778 / 0.228 | 0.805 / 0.555 | 0.904 / 0.451 | 0.845 / 0.648 | 0.920 / 0.513 |
| v2 best_auroc (step 5,100) | 0.639 / 0.306 | 0.766 / 0.218 | 0.790 / 0.523 | 0.885 / 0.353 | 0.829 / 0.610 | 0.905 / 0.462 |

Pooled over the 20 no-P network scores: v3 best_combo 0.791 / 0.409 vs v2 best_combo 0.782 / 0.386. Pooled over the 10 KO+KD with-P scores: v3 best_combo 0.887 / 0.587 vs v2 best_combo 0.882 / 0.580.

## 3. GeneSPIDER held-out

Mean AUROC / AUPR, n=200 each. Single-cell rows are `logfc` only.

| Method | Bulk with P | Bulk no P | sc logfc with P | sc logfc no P |
|---|---:|---:|---:|---:|
| v3 best_combo | 0.730 / 0.354 | 0.701 / 0.292 | 0.634 / 0.198 | 0.595 / 0.152 |
| v3 best_auroc | 0.733 / 0.359 | 0.701 / 0.287 | 0.635 / 0.200 | 0.594 / 0.153 |
| v2 best_combo (step 5,300) | 0.733 / 0.354 | 0.693 / 0.269 | 0.633 / 0.191 | 0.589 / 0.144 |
| v2 best_auroc (step 5,100) | 0.723 / 0.345 | 0.696 / 0.282 | 0.634 / 0.191 | 0.589 / 0.146 |

## Takeaway

On BEELINE, curated performance improved, synthetic performance dropped, and overall AUROC rose modestly, but v3 does not close the gap to PIDC, PPCOR, GENIE3, or GRNBoost2 on overall BEELINE AUROC. DREAM4 bulk and GeneSPIDER bulk / sc logfc are retained relative to v2.

Re-run with `python eval_avici_v3/run_all_v3.py --checkpoint-root runs/avici_grn_v3 --dream4-root data/dream4 --beeline-root data/beeline`.
