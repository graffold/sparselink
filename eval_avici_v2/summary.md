# avici_grn_v2 Benchmark Evaluation Summary

Evaluated **avici_grn_v2** checkpoints (`best_combo` at step 5,300, sha256 `976013fc4e6cfc2c5914beeb1ad1b1ec0fc456a8e447e634e454e1fb8b5e9d47`; `best_auroc` at step 5,100, sha256 `7e5ee0e26a267bdcebe07ced728d5ef82d82eddf08733d3d2480c783ddd9b65f`, `prob_signed`) on `dc M1` across the exact held-out GeneSPIDER (with `P` and `P=None`), DREAM4 OOD, and BEELINE OOD suites, compared side-by-side against `avici_grn_v1`, `GENIE3`, `GRNBoost2`, `TIGRESS`, and `LSCO`.

- Verification: **0 errors, 0 NaNs** across all 3,420 `avici_v2` dataset evaluations (1,600 GeneSPIDER with `P`, 1,600 GeneSPIDER `P=None`, 60 DREAM4 runs, 160 BEELINE runs).
- Training status on `dc m5` (PID `91059`): still running cleanly at step 6,100/10,000 (~1h40m elapsed, ETA ~6:35-6:45 PM CET); validation plateaued around step 5,300-5,400 (`combo` 0.5578 at step 5,300 vs 0.5584 at step 5,400).

## 1. Held-Out GeneSPIDER (with P & P=None Ablation)

### Overall AUROC / AUPR (All Sizes N10 + N50 + N100)
| Method | Bulk (n=200) | sc logfc (n=200) | sc counts (n=200) | sc log1p (n=200) |
|---|---:|---:|---:|---:|
| avici_v2_best_combo (with P) | 0.733 / 0.354 | 0.633 / 0.191 | 0.570 / 0.130 | 0.569 / 0.131 |
| avici_v2_best_auroc (with P) | 0.723 / 0.345 | 0.634 / 0.191 | 0.564 / 0.128 | 0.565 / 0.128 |
| avici_v1_best_combo (with P) | 0.723 / 0.334 | 0.627 / 0.185 | 0.564 / 0.129 | 0.565 / 0.130 |
| avici_v1_best_auroc (with P) | 0.725 / 0.338 | 0.626 / 0.187 | 0.566 / 0.132 | 0.567 / 0.132 |
| avici_v2_best_combo (no P) | 0.693 / 0.269 | 0.589 / 0.144 | 0.551 / 0.117 | 0.549 / 0.117 |
| avici_v2_best_auroc (no P) | 0.696 / 0.282 | 0.589 / 0.146 | 0.548 / 0.117 | 0.547 / 0.116 |
| avici_v1_best_combo (no P) | 0.658 / 0.210 | 0.585 / 0.139 | 0.563 / 0.121 | 0.562 / 0.120 |
| avici_v1_best_auroc (no P) | 0.663 / 0.225 | 0.586 / 0.140 | 0.560 / 0.120 | 0.555 / 0.118 |
| GENIE3 (no P) | 0.668 / 0.231 | 0.510 / 0.120 | 0.499 / 0.093 | 0.499 / 0.103 |
| GRNBoost2 (no P) | 0.645 / 0.199 | 0.513 / 0.113 | 0.501 / 0.098 | 0.504 / 0.102 |
| TIGRESS (no P) | 0.594 / 0.148 | 0.516 / 0.110 | 0.497 / 0.094 | 0.500 / 0.100 |
| LSCO (with P) | 0.597 / 0.121 | 0.521 / 0.107 | 0.510 / 0.100 | 0.497 / 0.097 |

### Bulk by Network Size (AUROC / AUPR)
| Method | N10 | N50 | N100 |
|---|---:|---:|---:|
| avici_v2_best_combo (with P) | 0.556 / 0.268 | 0.753 / 0.340 | 0.802 / 0.412 |
| avici_v2_best_auroc (with P) | 0.550 / 0.261 | 0.745 / 0.335 | 0.788 / 0.398 |
| avici_v1_best_combo (with P) | 0.543 / 0.257 | 0.741 / 0.319 | 0.795 / 0.388 |
| avici_v1_best_auroc (with P) | 0.542 / 0.256 | 0.743 / 0.323 | 0.798 / 0.395 |
| avici_v2_best_combo (no P) | 0.529 / 0.238 | 0.701 / 0.241 | 0.767 / 0.312 |
| avici_v2_best_auroc (no P) | 0.539 / 0.242 | 0.705 / 0.259 | 0.766 / 0.326 |
| avici_v1_best_combo (no P) | 0.528 / 0.233 | 0.658 / 0.189 | 0.724 / 0.218 |
| avici_v1_best_auroc (no P) | 0.527 / 0.236 | 0.660 / 0.202 | 0.734 / 0.243 |
| GENIE3 (no P) | 0.533 / 0.229 | 0.669 / 0.210 | 0.735 / 0.253 |
| GRNBoost2 (no P) | 0.518 / 0.227 | 0.647 / 0.174 | 0.702 / 0.211 |
| TIGRESS (no P) | 0.493 / 0.214 | 0.600 / 0.134 | 0.638 / 0.128 |
| LSCO (with P) | 0.511 / 0.231 | 0.594 / 0.099 | 0.644 / 0.089 |

### Single-Cell logfc by Network Size (AUROC / AUPR)
| Method | N10 | N50 | N100 |
|---|---:|---:|---:|
| avici_v2_best_combo (with P) | 0.536 / 0.242 | 0.653 / 0.186 | 0.662 / 0.169 |
| avici_v2_best_auroc (with P) | 0.538 / 0.248 | 0.654 / 0.188 | 0.661 / 0.165 |
| avici_v1_best_combo (with P) | 0.545 / 0.244 | 0.647 / 0.180 | 0.649 / 0.162 |
| avici_v1_best_auroc (with P) | 0.545 / 0.240 | 0.645 / 0.182 | 0.646 / 0.166 |
| avici_v2_best_combo (no P) | 0.520 / 0.229 | 0.601 / 0.131 | 0.610 / 0.114 |
| avici_v2_best_auroc (no P) | 0.522 / 0.231 | 0.603 / 0.137 | 0.609 / 0.113 |
| avici_v1_best_combo (no P) | 0.532 / 0.233 | 0.591 / 0.123 | 0.605 / 0.109 |
| avici_v1_best_auroc (no P) | 0.534 / 0.235 | 0.600 / 0.126 | 0.597 / 0.105 |
| GENIE3 (no P) | 0.513 / 0.221 | 0.511 / 0.102 | 0.508 / 0.088 |
| GRNBoost2 (no P) | 0.507 / 0.219 | 0.512 / 0.098 | 0.518 / 0.085 |
| TIGRESS (no P) | 0.505 / 0.220 | 0.521 / 0.090 | 0.517 / 0.074 |
| LSCO (with P) | 0.502 / 0.213 | 0.522 / 0.086 | 0.530 / 0.075 |

## 2. DREAM4 In Silico Challenge (OOD, Nonlinear GeneNetWeaver ODEs)

### Mean AUROC / AUPR (5 networks each)
| Method | Size10 MF | Size100 MF | Size10 KO+KD | Size100 KO+KD |
|---|---:|---:|---:|---:|
| avici_v2_best_combo (no P) | 0.639 / 0.312 | 0.778 / 0.228 | 0.805 / 0.555 | 0.904 / 0.451 |
| avici_v2_best_auroc (no P) | 0.639 / 0.306 | 0.766 / 0.218 | 0.790 / 0.523 | 0.885 / 0.353 |
| avici_v2_best_combo (with P) | - | - | 0.845 / 0.648 | 0.920 / 0.513 |
| avici_v2_best_auroc (with P) | - | - | 0.829 / 0.610 | 0.905 / 0.462 |
| avici_v1_best_combo (no P) | 0.552 / 0.236 | 0.548 / 0.026 | 0.643 / 0.274 | 0.633 / 0.064 |
| avici_v1_best_auroc (no P) | 0.535 / 0.229 | 0.553 / 0.025 | 0.667 / 0.290 | 0.634 / 0.064 |
| avici_v1_best_combo (with P) | - | - | 0.566 / 0.233 | 0.577 / 0.030 |
| avici_v1_best_auroc (with P) | - | - | 0.545 / 0.235 | 0.618 / 0.040 |
| GENIE3 (no P) | 0.588 / 0.320 | 0.746 / 0.187 | 0.692 / 0.349 | 0.795 / 0.131 |
| GRNBoost2 (no P) | 0.523 / 0.249 | 0.736 / 0.172 | 0.611 / 0.264 | 0.774 / 0.117 |
| TIGRESS (no P) | 0.624 / 0.331 | 0.662 / 0.151 | 0.638 / 0.286 | 0.694 / 0.071 |
| LSCO (with P) | - | - | 0.675 / 0.344 | 0.565 / 0.026 |

### DREAM4 Size100 Per-Network Breakdown (`avici_v2_best_combo` vs `GENIE3` & `GRNBoost2`)
**Size100 Multifactorial** (AUROC / AUPR):
| Method | Net 1 | Net 2 | Net 3 | Net 4 | Net 5 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| avici_v2_best_combo (no P) | 0.781 / 0.193 | 0.759 / 0.211 | 0.736 / 0.190 | 0.784 / 0.281 | 0.830 / 0.264 | 0.778 / 0.228 |
| GENIE3 | 0.738 / 0.159 | 0.694 / 0.126 | 0.761 / 0.213 | 0.767 / 0.218 | 0.770 / 0.218 | 0.746 / 0.187 |
| GRNBoost2 | 0.701 / 0.139 | 0.696 / 0.134 | 0.743 / 0.221 | 0.772 / 0.186 | 0.770 / 0.181 | 0.736 / 0.172 |

**Size100 KO+KD (no P vs with P)** (AUROC / AUPR):
| Method | Net 1 | Net 2 | Net 3 | Net 4 | Net 5 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| avici_v2_best_combo (no P) | 0.940 / 0.559 | 0.898 / 0.432 | 0.907 / 0.483 | 0.874 / 0.420 | 0.903 / 0.359 | 0.904 / 0.451 |
| avici_v2_best_combo (with P) | 0.946 / 0.576 | 0.925 / 0.548 | 0.915 / 0.525 | 0.900 / 0.510 | 0.915 / 0.404 | 0.920 / 0.513 |
| GENIE3 | 0.816 / 0.141 | 0.761 / 0.117 | 0.791 / 0.144 | 0.828 / 0.140 | 0.776 / 0.114 | 0.795 / 0.131 |
| GRNBoost2 | 0.759 / 0.115 | 0.750 / 0.123 | 0.787 / 0.127 | 0.803 / 0.133 | 0.770 / 0.089 | 0.774 / 0.117 |

## 3. BEELINE Single-Cell OOD (M=2000 cells, P=None, 10 replicates/network)

### 3A. Curated BoolODE Networks (40 datasets)
Format: AUROC / AUPR (AUPR ratio)
| Method | GSD | HSC | VSC | mCAD | Overall Mean |
|---|---:|---:|---:|---:|---:|
| avici_v2_best_combo (no P) | 0.532 / 0.240 (1.08x) | 0.635 / 0.355 (1.50x) | 0.760 / 0.556 (2.07x) | 0.313 / 0.622 (0.96x) | 0.560 / 0.443 (1.40x) |
| avici_v2_best_auroc (no P) | 0.535 / 0.245 (1.10x) | 0.657 / 0.364 (1.54x) | 0.749 / 0.532 (1.99x) | 0.270 / 0.570 (0.88x) | 0.553 / 0.428 (1.38x) |
| avici_v1_best_combo (no P) | 0.581 / 0.273 (1.23x) | 0.582 / 0.351 (1.48x) | 0.733 / 0.640 (2.39x) | 0.514 / 0.672 (1.03x) | 0.603 / 0.484 (1.53x) |
| avici_v1_best_auroc (no P) | 0.590 / 0.281 (1.26x) | 0.542 / 0.276 (1.17x) | 0.700 / 0.617 (2.30x) | 0.567 / 0.702 (1.08x) | 0.599 / 0.469 (1.45x) |
| GENIE3 | 0.573 / 0.261 (1.17x) | 0.787 / 0.500 (2.12x) | 0.782 / 0.725 (2.71x) | 0.310 / 0.548 (0.84x) | 0.613 / 0.508 (1.71x) |
| GRNBoost2 | 0.601 / 0.318 (1.43x) | 0.701 / 0.433 (1.83x) | 0.785 / 0.593 (2.21x) | 0.332 / 0.577 (0.89x) | 0.605 / 0.480 (1.59x) |
| TIGRESS | 0.595 / 0.266 (1.20x) | 0.645 / 0.311 (1.32x) | 0.653 / 0.366 (1.36x) | 0.553 / 0.686 (1.06x) | 0.611 / 0.407 (1.23x) |

### 3B. Synthetic Trajectory Networks (40 datasets)
Format: AUROC / AUPR (AUPR ratio)
| Method | dyn-LI | dyn-BF | dyn-CY | dyn-TF | Overall Mean |
|---|---:|---:|---:|---:|---:|
| avici_v2_best_combo (no P) | 0.782 / 0.472 (2.83x) | 0.668 / 0.403 (1.69x) | 0.743 / 0.369 (1.84x) | 0.642 / 0.569 (1.88x) | 0.709 / 0.453 (2.06x) |
| avici_v2_best_auroc (no P) | 0.760 / 0.382 (2.29x) | 0.665 / 0.387 (1.63x) | 0.738 / 0.362 (1.81x) | 0.666 / 0.605 (1.99x) | 0.707 / 0.434 (1.93x) |
| avici_v1_best_combo (no P) | 0.776 / 0.506 (3.04x) | 0.551 / 0.325 (1.36x) | 0.738 / 0.471 (2.35x) | 0.574 / 0.357 (1.17x) | 0.660 / 0.415 (1.98x) |
| avici_v1_best_auroc (no P) | 0.737 / 0.499 (2.99x) | 0.545 / 0.337 (1.41x) | 0.719 / 0.430 (2.15x) | 0.522 / 0.329 (1.09x) | 0.631 / 0.399 (1.91x) |
| GENIE3 | 0.848 / 0.435 (2.61x) | 0.659 / 0.372 (1.56x) | 0.735 / 0.349 (1.74x) | 0.672 / 0.540 (1.78x) | 0.729 / 0.424 (1.92x) |
| GRNBoost2 | 0.798 / 0.430 (2.58x) | 0.699 / 0.419 (1.76x) | 0.766 / 0.375 (1.88x) | 0.677 / 0.507 (1.67x) | 0.735 / 0.433 (1.97x) |
| TIGRESS | 0.853 / 0.454 (2.72x) | 0.627 / 0.296 (1.24x) | 0.777 / 0.360 (1.80x) | 0.588 / 0.351 (1.16x) | 0.711 / 0.365 (1.73x) |

