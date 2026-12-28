# Swarm ablation and pairwise benchmark summary

Verified table recomputed from stored evaluation files. Format is AUROC/AUPR, with BEELINE AUPR ratio in parentheses. BEELINE = 80 datasets, full cells M=2000, P=None. GeneSPIDER sc = `logfc` variant, n=200. Scoring is directed `prob_signed` unless noted.

| Model | BEELINE Synthetic (40) | BEELINE Curated (40) | BEELINE Overall (80) | DREAM4 pooled no P (20) | DREAM4 pooled KO+KD with P (10) | GS bulk with P | GS bulk no P | GS sc logfc with P | GS sc logfc no P |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v2 best_combo (step 5,300; PR #4 baseline, from eval_avici_v3/summary.md) | 0.709/0.453 (2.06x) | 0.560/0.443 (1.40x) | 0.635/0.448 (1.73x) | 0.782/0.386 | 0.882/0.580 | 0.733/0.354 | 0.693/0.269 | 0.633/0.191 | 0.589/0.144 |
| v3 best_combo (step 2,400) | 0.6741/0.4126 (1.88x) | 0.6180/0.4722 (1.52x) | 0.6461/0.4424 (1.70x) | 0.7912/0.4086 | 0.8873/0.5868 | 0.7304/0.3542 | 0.7015/0.2915 | 0.6345/0.1985 | 0.5950/0.1523 |
| PairwiseGRNModel best_combo (step 3,800) | 0.7349/0.4787 (2.22x) | 0.5800/0.4422 (1.43x) | 0.6575/0.4604 (1.82x) | 0.7567/0.2741 | 0.8638/0.5578 | 0.7223/0.3465 | 0.6495/0.2345 | 0.6267/0.1767 | 0.5632/0.1244 |
| (1) Distillation lam=0.5, best_distill (step 50) | 0.7041/0.4443 (2.08x) | 0.6168/0.5173 (1.70x) | 0.6604/0.4808 (1.89x) | 0.7931/0.3658 | 0.8659/0.5305 | 0.7265/0.3498 | 0.6929/0.2693 | 0.6283/0.1948 | 0.5910/0.1479 |
| (2) Frozen v3 + residual edge head h64 | 0.7057/0.4297 (2.00x) | 0.5935/0.4656 (1.51x) | 0.6496/0.4477 (1.76x) | 0.7919/0.4059 | 0.8846/0.5824 | 0.7292/0.3496 | 0.7035/0.2941 | 0.6350/0.1978 | 0.5952/0.1529 |
| (2) Frozen v3 + residual edge head h128 | 0.7045/0.4897 (2.26x) | 0.5722/0.4057 (1.28x) | 0.6383/0.4477 (1.77x) | 0.7889/0.4019 | 0.8880/0.5911 | 0.7303/0.3533 | 0.7014/0.2888 | 0.6342/0.1974 | 0.5952/0.1536 |
| (3) Richer simulator, best_richer (step 400) | 0.6665/0.3915 (1.80x) | 0.6049/0.4926 (1.58x) | 0.6357/0.4420 (1.69x) | 0.7904/0.4030 | 0.8855/0.5789 | 0.7243/0.3444 | 0.7001/0.2893 | 0.6340/0.1911 | 0.5934/0.1477 |
| (3) Richer simulator, best_combo (step 500) | 0.6538/0.3602 (1.64x) | 0.5944/0.4941 (1.59x) | 0.6241/0.4272 (1.62x) | 0.7942/0.3994 | 0.8922/0.5848 | 0.7269/0.3500 | 0.7025/0.2940 | 0.6360/0.1953 | 0.5943/0.1501 |
| (4) Pairwise + knockout-spike channels, best_combo | 0.6930/0.4523 (2.18x) | 0.5829/0.4437 (1.40x) | 0.6380/0.4480 (1.79x) | 0.7801/0.3687 | 0.8822/0.5896 | 0.7175/0.3442 | 0.6765/0.2471 | 0.6127/0.1717 | 0.5763/0.1342 |
| (5) qnorm retrain, directed (step 600) | 0.7679/0.5220 (2.37x) | 0.5712/0.4544 (1.49x) | 0.6695/0.4882 (1.93x) | 0.7663/0.3459 | 0.8384/0.4642 | 0.7139/0.3267 | 0.6323/0.1967 | 0.6013/0.1662 | 0.5704/0.1323 |
| PIDC (baseline) | 0.779/0.462 (2.04x) | 0.600/0.486 (1.62x) | 0.689/0.474 (1.83x) | | | | | | |
| PPCOR (baseline) | 0.771/0.496 (2.30x) | 0.600/0.483 (1.60x) | 0.685/0.489 (1.95x) | | | | | | |
| GENIE3 (baseline) | 0.729/0.424 (1.92x) | 0.613/0.508 (1.71x) | 0.671/0.466 (1.82x) | | | | | | |
| GRNBoost2 (baseline) | 0.735/0.433 (1.97x) | 0.605/0.480 (1.59x) | 0.670/0.457 (1.78x) | | | | | | |

## Notes

- v2, PIDC, PPCOR, GENIE3, and GRNBoost2 rows are quoted from `eval_avici_v3/summary.md`. They were not recomputed in the verification pass because those jsonl files were not copied.
- Every recomputed row matches the summary JSON written by the original eval run, with 0 errors and 0 NaNs.
- Distillation GeneSPIDER sc: the distill `summary.json` reports 0.588/0.151 (with P) and 0.562/0.126 (no P), which averages all three sc variants (n=600). This table uses `logfc` only (n=200), to match the other rows.
- Frozen-head backbone rows reproduce v3 best_combo within 0.001 (BEELINE 0.6451/0.4418 vs 0.6461/0.4424).
- qnorm: symmetrization was chosen on synthetic validation and came out **directed**. The diagnostic `sym_mean` BEELINE score is 0.681/0.464, but it was not the selected mode. The earlier post-hoc v3 `qnorm_sym_mean` 0.687/0.464 was chosen after seeing BEELINE and is not a selected result.
- qnorm checkpoint caveat: the evaluated checkpoint was `runs/swarm_qnorm/best_combo` step 600, sha256 `18ed83e5...`. An unrelated 800-step qnorm job later overwrote that directory on the M1; it now holds step 800, sha256 `1663a4c5...`. The jsonl results still describe step 600. The saved weights can no longer reproduce them without retraining. The evaluation files and exact training config are preserved.
- Direction 4 zero-spike ablation (best_combo, spike channels zeroed at inference): BEELINE overall 0.6380/0.4480 -> 0.6566/0.4893; DREAM4 pooled no P 0.7801/0.3687 -> 0.6877/0.2290; DREAM4 with P 0.8822/0.5896 -> 0.7704/0.4444. The spike channels help DREAM4 perturbation settings and hurt BEELINE.
- Pairwise best_auroc (step 4,000): BEELINE overall 0.6548/0.4552. Spike best_auroc: 0.6402/0.4487.
- Headline: qnorm retrain is best on BEELINE overall (0.6695/0.4882), then distillation (0.6604/0.4808), then pairwise (0.6575/0.4604). All still trail PIDC (0.689/0.474) and PPCOR (0.685/0.489) on AUROC. qnorm and distillation trade off DREAM4 and GeneSPIDER against v3.

Negative results included: richer-simulator fine-tuning lowered BEELINE overall relative to v3; spike channels lowered BEELINE overall relative to the 18-channel pairwise model; frozen-head h128 raised BEELINE synthetic AUPR but lowered curated scores.
