# Changelog

All notable changes to sparselink will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- High-IAA NumPy stabilization now restores Hurwitz stability after diagonal IAA stretching and redraws infeasible topologies, so `generate_grn(..., iaa="high")` no longer raises on some small-world draws when `cvxpy` is absent
- `train-grn` retries rare unstable/non-finite synthetic draws and writes `weights.safetensors` / `config.json` at validation intervals and on completion
- `train-grn` keeps the best-validation checkpoint instead of overwriting it with final-step weights
- Held-out size filters match `N10` / `N50` / `N100` as tokens so `--sizes N10` no longer selects `N100`

### Added
- AVICI-style raw-matrix 2D alternating-attention GRN transformer (`avici_grn`) with 11-channel features, dual-temperature ranking / focal BCE / signed Huber loss, synthetic bulk + single-cell stream, and `config.json` + `weights.safetensors` checkpoints
- `train-avici-grn` CLI and registry method `avici_grn` (`P` optional; default `prob_signed` scores)
- DREAM4 (`InSilico_Size10` / `Size100`) and BEELINE loaders, directed evaluation, AUPR ratio, and `bench-grn` runner with optional `P` ablation
- `avici_grn` v2 training mix: Hill-kinetics ODE/SDE simulator, `--data-mix v2`, 72-example 8-regime validation, and `--init-from` warm start
- `avici_grn` v3 mix (`--data-mix v3`) with `hill_sc_traj` developmental trajectories and an 84-example validation set; `--data-mix` still defaults to `v1`
- `PairwiseGRNModel` with 18-channel pairwise features, `edge_priors.py`, and `train-pairwise-grn`
- Swarm ablation utilities under `sparselink.avici_grn.ablations` (qnorm, spike channels, richer single-cell simulator, residual edge head, distillation helpers)
- Optional `sparselink[mlx]` extra and MLX neural GRN inferer (`neural_grn`) with permutation-equivariant features and axial-attention refinement
- `train-grn` / `eval-grn` CLIs for local Apple Silicon training on synthetic GeneSPIDER + `scdata` and zero-shot held-out `SNR10` evaluation
- GeneSPIDER / GeneSNAKE synthetic GRN generator (`random`, `scalefree`, `smallworld`, `smallworld_scalefree`) with IAA-targeted stabilization and exact `SNR_L` bulk simulation
- Single-cell simulator ported from MATLAB `datastruct.scdata`
- Held-out Bitbucket `gs-datasets` / `gs-networks` loader (pinned commits) kept separate from training data
- Perturbation-aware benchmark runner path (`X = Y.T`, `y = P.T`)

### Removed
- GeneSpider-specific synthetic data generation (`generate_expression`, SNR model)
- NestBoot bootstrap aggregation module (moved to GeneSpider CLI)
- Interactive HTML dashboard (`sparselink-dashboard` entry point)

### Changed
- Synthetic data generation now uses a generic linear model (`generate_data`)
- Benchmark parameters use `n_nodes` / `noise_std` instead of `n_genes` / `snr`
- Method docstrings use domain-agnostic terminology (features instead of genes)

### Changed
- **Breaking:** Renamed `generate_expression` to `generate_data` in `sparselink.bench.synthetic`
- **Breaking:** `BenchmarkConfig` field `n_genes` renamed to `n_nodes`, `snr` renamed to `noise_std`
- **Breaking:** CLI flags `--n-genes` and `--snr` replaced by `--n-nodes` and `--noise-std`

### Removed
- **Breaking:** NestBoot integration removed from `BenchmarkConfig` and `run_benchmark` — fields `bootstrap`, `n_bootstraps`, `n_nestings`, `fdr` and the corresponding CLI flags are no longer available; use `NestBoot` directly via the Python API instead
- CLI flags `--bootstrap`, `--n-bootstraps`, `--n-nestings`, `--fdr` removed from `sparselink bench`

### Changed (TUI)
- TUI benchmark wizard: "Network size (genes)" renamed to "Network size (nodes)"
- TUI benchmark wizard: "SNR levels" replaced by "Noise levels" (defaults: 0.01, 0.1, 1.0)

### Removed (TUI)
- NestBoot configuration removed from TUI benchmark wizard — use `NestBoot` directly via the Python API instead

### Removed (CLI)
- **Breaking:** `sparselink-dashboard` CLI entry point removed

## [1.0.0] - 2026-04-11

### Added
- Unified `fit(X) -> InferenceResult` interface via `InferenceMethod` base class
- Method registry with `@registry.register` decorator for discovery
- Common types: `AdjacencyMatrix`, `EdgeList`, `InferenceResult`, `InputData`
- 20 inference methods across 5 categories:
  - Regularization: Lasso, Elastic Net, Ridge, LSCO
  - Information-theoretic: CLR, Partial Correlation
  - Causal: PCMCI, Granger Causality, Transfer Entropy
  - Graphical models: Graphical LASSO, GLASSO+StARS, Neighborhood Selection
  - Tree/stability: GENIE3, TIGRESS
  - Constraint-based: PC, FCI
  - Continuous optimization: NOTEARS, DAG-GNN
  - Bayesian: BDeu, BGe
- `sparselink.bench` module: synthetic data, evaluation metrics, NestBoot, pipeline runner, CLI
- Full PEP 561 type annotations (py.typed)
- 94% test coverage with pytest-cov gate at 80%

[Unreleased]: https://github.com/dcolinmorgan/pyGS/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/dcolinmorgan/pyGS/releases/tag/v1.0.0
