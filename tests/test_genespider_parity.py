"""Offline GeneSPIDER / GeneSNAKE parity tests.

Fixtures are committed JSON snippets from the pinned Bitbucket
``gs-datasets`` and ``gs-networks`` commits. These tests never hit the
network.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2

import sparselink.methods  # noqa: F401
from sparselink.bench.genespider import (
    GENESPIDER_ALPHA,
    generate_grn,
    generate_topology,
    iaa,
    noise_std_snr_l,
    perturbation_design,
    simulate_bulk,
    snr_l,
    snr_phi,
    stabilize,
    static_gain,
)
from sparselink.bench.gs_loader import (
    GS_DATASETS_COMMIT,
    GS_NETWORKS_COMMIT,
    GsBenchmarkLoader,
    load_dataset_file,
    load_network_file,
    parse_gs_json,
)
from sparselink.bench.metrics import evaluate
from sparselink.bench.runner import (
    BenchmarkConfig,
    fit_perturbation_method,
    run_benchmark,
    run_heldout_benchmark,
)
from sparselink.bench.scdata import dropout_probability, simulate_single_cell

FIXTURES = Path(__file__).parent / "fixtures"
DATASET_SNR10 = (
    FIXTURES
    / "gs-datasets"
    / "N10"
    / "Tjarnberg-ID1005621-D20151111-N10-E30-SNR10-IDY1005621.json"
)
DATASET_SNR1000 = (
    FIXTURES
    / "gs-datasets"
    / "N10"
    / "Tjarnberg-ID1005621-D20151111-N10-E30-SNR1000-IDY1005621.json"
)
NETWORK_RANDOM = (
    FIXTURES
    / "gs-networks"
    / "random"
    / "N10"
    / "Tjarnberg-D20131025-random-N10-L25-ID1005621.json"
)


class TestStaticGainAndBulkModel:
    def test_gain_is_negative_inverse(self) -> None:
        A = generate_grn(8, topology="random", sparsity=0.3, iaa="low", seed=0)
        G = static_gain(A)
        np.testing.assert_allclose(G, -np.linalg.inv(A), atol=1e-10)

    def test_bulk_observation_model(self) -> None:
        A = generate_grn(8, topology="random", sparsity=0.3, iaa="low", seed=1)
        data = simulate_bulk(A, snr_l_target=1.0, replicates=3, seed=1)
        np.testing.assert_allclose(data.G, -np.linalg.inv(A), atol=1e-10)
        np.testing.assert_allclose(data.X_true, data.G @ (data.P + data.F), atol=1e-10)
        np.testing.assert_allclose(data.Y, data.X_true + data.E, atol=1e-12)
        assert data.P.shape == (8, 24)

    def test_multigene_perturbation_design(self) -> None:
        P = np.array([[1.0, 0.5], [0.0, -1.0], [0.2, 0.0]])
        out = perturbation_design(3, P=P)
        np.testing.assert_array_equal(out, P)

    def test_knockdown_sign(self) -> None:
        P = perturbation_design(4, replicates=2, sign=-1.0)
        assert P.shape == (4, 8)
        np.testing.assert_array_equal(P[:, :4], -np.eye(4))


class TestSNRLParity:
    def test_alpha_is_one_percent(self) -> None:
        assert GENESPIDER_ALPHA == 0.01

    def test_snr_l_matches_tjarnberg_snr10_fixture(self) -> None:
        ds = load_dataset_file(DATASET_SNR10)
        net = load_network_file(NETWORK_RANDOM)
        X_true = ds.Y - ds.E
        computed = snr_l(X_true, ds.lambda_, alpha=0.01)
        assert ds.snr_tag == "SNR10"
        assert ds.snr_l == pytest.approx(0.01)
        assert computed == pytest.approx(0.01, rel=1e-6, abs=1e-8)
        # Reconstruct SNR_L from the published formula explicitly.
        sigma = float(np.min(np.linalg.svd(X_true, compute_uv=False)))
        chi = float(chi2.ppf(0.99, ds.P.size))
        explicit = sigma / np.sqrt(chi * ds.lambda_)
        assert explicit == pytest.approx(0.01, rel=1e-6, abs=1e-8)
        np.testing.assert_allclose(X_true, net.G @ (ds.P + ds.F), atol=1e-8)
        np.testing.assert_allclose(net.G, -np.linalg.inv(net.A), atol=1e-8)

    def test_snr1000_tag_maps_to_one(self) -> None:
        ds = load_dataset_file(DATASET_SNR1000)
        assert ds.snr_tag == "SNR1000"
        assert ds.snr_l == pytest.approx(1.0)

    def test_generated_snr_l_matches_target(self) -> None:
        A = generate_grn(10, topology="scalefree", sparsity=0.3, iaa="low", seed=2)
        data = simulate_bulk(A, snr_l_target=0.01, seed=2)
        assert data.snr_l == pytest.approx(0.01, rel=1e-6)
        std = noise_std_snr_l(data.X_true, 0.01)
        assert std == pytest.approx(np.sqrt(data.lambda_), rel=1e-10)

    def test_snr_phi_positive(self) -> None:
        A = generate_grn(8, seed=3)
        data = simulate_bulk(A, snr_l_target=1.0, seed=3)
        assert snr_phi(data.X_true, data.E) > 0.0


class TestStabilizeAndTopologies:
    @pytest.mark.parametrize(
        "topology",
        ["random", "scalefree", "smallworld", "smallworld_scalefree"],
    )
    def test_all_topologies_shape_and_diagonal(self, topology: str) -> None:
        A = generate_grn(10, topology=topology, sparsity=0.3, iaa="low", seed=4)
        assert A.shape == (10, 10)
        assert np.all(np.diag(A) < 0.0)
        assert float(np.std(np.diag(A))) > 0.0

    def test_genesnake_scalefree_parameters(self) -> None:
        A = generate_topology(
            12,
            topology="scalefree",
            sparsity=3.0,
            seed=5,
            scalefree_style="genesnake",
            alpha=1.2,
            pasign=0.62,
        )
        assert A.shape == (12, 12)
        assert np.count_nonzero(A) > 0
        off = A.copy()
        np.fill_diagonal(off, 0.0)
        signs = off[off != 0.0]
        # Signed edges are +/-1 before stabilization.
        assert set(np.unique(np.sign(signs))).issubset({-1.0, 1.0})

    def test_low_iaa_bound(self) -> None:
        n = 10
        A = generate_grn(n, topology="random", sparsity=0.25, iaa="low", seed=6)
        assert iaa(A) < n / 2.0
        assert np.all(np.real(np.linalg.eigvals(A)) < 0.0)

    def test_high_iaa_bound(self) -> None:
        n = 10
        A = generate_grn(n, topology="random", sparsity=0.25, iaa="high", seed=7)
        assert iaa(A) > 2.0 * n
        assert np.all(np.real(np.linalg.eigvals(A)) < 0.0)

    def test_high_iaa_smallworld_previously_unstable_seeds(self) -> None:
        n = 10
        for topology in ("smallworld", "smallworld_scalefree"):
            for seed in (28, 32, 98, 120):
                A = generate_grn(
                    n,
                    topology=topology,
                    sparsity=0.25,
                    iaa="high",
                    seed=seed,
                    use_cvxpy=False,
                )
                assert A.shape == (n, n)
                assert np.all(np.isfinite(A))
                assert np.all(np.diag(A) < 0.0)
                assert iaa(A) > 2.0 * n
                assert np.all(np.real(np.linalg.eigvals(A)) < 0.0)

    def test_high_iaa_stress_all_topologies_and_sizes(self) -> None:
        topologies = ("random", "scalefree", "smallworld", "smallworld_scalefree")
        sizes = (10, 50, 100)
        generated = 0
        for n in sizes:
            sparsity = 0.25 if n == 10 else 0.1
            for topology in topologies:
                for seed in range(18):
                    A = generate_grn(
                        n,
                        topology=topology,
                        sparsity=sparsity,
                        iaa="high",
                        seed=seed,
                        sign=bool(seed % 2),
                        use_cvxpy=False,
                    )
                    generated += 1
                    assert A.shape == (n, n)
                    assert np.all(np.isfinite(A))
                    assert np.all(np.diag(A) < 0.0)
                    assert iaa(A) > 2.0 * n
                    assert np.all(np.real(np.linalg.eigvals(A)) < 0.0)
                    if seed % 2:
                        raw = generate_topology(
                            n, topology=topology, sparsity=sparsity, seed=seed
                        )
                        np.fill_diagonal(raw, -1.0)
                        signed = stabilize(
                            raw, iaa="high", sign=True, seed=seed, use_cvxpy=False
                        )
                        off = ~np.eye(n, dtype=bool)
                        mask = (np.abs(raw) > 0.0) & off
                        if np.any(mask):
                            assert np.all(np.sign(signed[mask]) == np.sign(raw[mask]))
                        assert np.all(np.isfinite(signed))
                        assert np.all(np.real(np.linalg.eigvals(signed)) < 0.0)
        assert generated >= 200

    def test_heterogeneous_negative_diagonals(self) -> None:
        A = generate_grn(12, topology="smallworld", sparsity=0.3, iaa="low", seed=8)
        diag = np.diag(A)
        assert np.all(diag < 0.0)
        assert float(np.std(diag)) > 1e-3
        # Not a uniform scalar shift of a zero diagonal.
        assert not np.allclose(diag, diag[0])

    def test_sparsity_preserved_off_diagonal(self) -> None:
        raw = generate_topology(10, topology="random", sparsity=0.25, seed=9)
        np.fill_diagonal(raw, -1.0)
        stable = stabilize(raw, iaa="low", seed=9, use_cvxpy=False)
        off = ~np.eye(10, dtype=bool)
        np.testing.assert_array_equal(raw[off] == 0.0, stable[off] == 0.0)

    def test_stabilize_rejects_unknown_iaa(self) -> None:
        with pytest.raises(ValueError):
            stabilize(np.eye(3), iaa="medium")


class TestSingleCell:
    def test_output_shapes_raw_counts(self) -> None:
        A = generate_grn(8, seed=10)
        sc = simulate_single_cell(A, replicates=3, n_clusts=5, seed=10, raw_counts=True)
        assert sc.Y.shape == (8, 24)
        assert sc.X.shape == (8, 24)
        assert sc.dropout_mask.shape == (8, 24)
        assert sc.control_counts.shape == (8, 24)
        assert sc.P.shape == (8, 24)
        assert sc.raw_counts is True
        assert sc.metadata["perturb_seq"] is False

    def test_log_fold_change_mode(self) -> None:
        A = generate_grn(6, seed=11)
        sc = simulate_single_cell(
            A, replicates=2, n_clusts=3, seed=11, raw_counts=False
        )
        assert sc.Y.shape == (6, 12)
        assert np.all(np.isfinite(sc.Y))

    def test_dropout_probability_monotonic_in_mean(self) -> None:
        means = np.array([0.1, 1.0, 10.0, 100.0])
        pk0 = dropout_probability(means, disper=1.0)
        assert np.all(np.diff(pk0) < 0.0)

    def test_dropout_mask_is_binary(self) -> None:
        A = generate_grn(6, seed=12)
        sc = simulate_single_cell(A, seed=12)
        assert set(np.unique(sc.dropout_mask)).issubset({0.0, 1.0})


class TestHeldOutLoader:
    def test_pinned_commits(self) -> None:
        assert GS_DATASETS_COMMIT == "d2047430263f5ffe473525c74b4318f723c23b0e"
        assert GS_NETWORKS_COMMIT == "0b3a66e67d776eadaa5d68667ad9c8fbac12ef85"

    def test_parse_obj_data(self) -> None:
        obj = parse_gs_json(DATASET_SNR10)
        assert "Y" in obj and "P" in obj and "SNR_L" in obj
        net = parse_gs_json(NETWORK_RANDOM)
        assert "A" in net and "G" in net

    def test_loader_filters_offline(self) -> None:
        loader = GsBenchmarkLoader(
            datasets_root=FIXTURES / "gs-datasets",
            networks_root=FIXTURES / "gs-networks",
            allow_download=False,
        )
        assert loader.held_out is True
        snr10 = loader.load_datasets(size="N10", snr="SNR10")
        assert len(snr10) == 1
        assert snr10[0].held_out is True
        assert snr10[0].n_nodes == 10
        random_nets = loader.load_networks(size="N10", topology="random")
        assert len(random_nets) == 1
        assert random_nets[0].topology == "random"
        swsf = loader.load_networks(size="N50", topology="smallworld_scalefree")
        assert len(swsf) == 1
        scalefree = loader.load_networks(topology="scalefree")
        smallworld = loader.load_networks(topology="smallworld")
        assert scalefree and smallworld
        topo_ds = loader.load_datasets(size=10, topology="random", snr=0.01)
        assert len(topo_ds) == 1

    def test_missing_root_without_download_raises(self, tmp_path: Path) -> None:
        loader = GsBenchmarkLoader(
            datasets_root=tmp_path / "missing-ds",
            networks_root=tmp_path / "missing-net",
            allow_download=False,
        )
        with pytest.raises(FileNotFoundError):
            loader.list_dataset_files()

    def test_heldout_not_marked_as_training(self) -> None:
        ds = load_dataset_file(DATASET_SNR10)
        net = load_network_file(NETWORK_RANDOM, topology="random")
        assert ds.held_out is True
        assert net.held_out is True
        A = generate_grn(6, seed=0)
        train = simulate_bulk(A, seed=0)
        assert train.metadata["held_out"] is False


class TestPerturbationRunner:
    def test_observational_runner_backwards_compatible(self) -> None:
        config = BenchmarkConfig(
            methods=["lasso"],
            n_datasets=1,
            n_nodes=8,
            n_samples=30,
            seed=0,
        )
        results = run_benchmark(config)
        assert len(results) == 1
        assert 0.0 <= results[0].metrics.auroc <= 1.0

    def test_perturbation_runner_uses_y_and_p(self) -> None:
        config = BenchmarkConfig(
            methods=["lsco", "lasso", "elastic_net"],
            n_datasets=1,
            n_nodes=8,
            topology="random",
            sparsity=0.3,
            seed=1,
            perturbation=True,
            snr_l=1.0,
            iaa="low",
            replicates=3,
        )
        results = run_benchmark(config)
        assert len(results) == 3
        assert {r.method for r in results} == {"lsco", "lasso", "elastic_net"}
        for r in results:
            assert 0.0 <= r.metrics.auroc <= 1.0

    def test_fit_perturbation_passes_transposes(self) -> None:
        A = generate_grn(6, seed=13)
        data = simulate_bulk(A, snr_l_target=10.0, seed=13)
        pred = fit_perturbation_method("lsco", data.Y, data.P)
        assert pred.shape == A.shape
        metrics = evaluate(A, pred)
        # High SNR LSCO should recover structure better than chance.
        assert metrics.auroc >= 0.5

    def test_heldout_benchmark_runner(self) -> None:
        loader = GsBenchmarkLoader(
            datasets_root=FIXTURES / "gs-datasets",
            networks_root=FIXTURES / "gs-networks",
            allow_download=False,
        )
        datasets = loader.load_datasets(size="N10", snr="SNR10")
        networks = loader.load_networks(size="N10", topology="random")
        results = run_heldout_benchmark(["lsco"], datasets, networks)
        assert len(results) == 1
        assert results[0].metrics.auroc >= 0.0

    def test_observational_method_on_perturbation_data(self) -> None:
        config = BenchmarkConfig(
            methods=["genie3"],
            n_datasets=1,
            n_nodes=6,
            seed=2,
            perturbation=True,
            snr_l=1.0,
        )
        results = run_benchmark(config)
        assert len(results) == 1

    def test_heldout_runner_rejects_unmatched_network(self) -> None:
        ds = load_dataset_file(DATASET_SNR10)
        with pytest.raises(KeyError):
            run_heldout_benchmark(["lsco"], [ds], [])


class TestErrorAndEdgePaths:
    def test_snr_helpers_and_validation(self) -> None:
        X = np.eye(3)
        assert snr_l(X, 0.0) == float("inf")
        assert snr_phi(X, np.zeros((3, 3))) == float("inf")
        with pytest.raises(ValueError):
            noise_std_snr_l(X, 0.0)
        with pytest.raises(ValueError):
            perturbation_design(3, P=np.ones((2, 2)))
        with pytest.raises(ValueError):
            perturbation_design(3, replicates=0)
        A = generate_topology(5, seed=0)
        assert A.shape == (5, 5)

    def test_topology_and_stabilize_validation(self) -> None:
        with pytest.raises(ValueError):
            generate_topology(1)
        with pytest.raises(ValueError):
            generate_topology(5, topology="lattice")
        with pytest.raises(ValueError):
            stabilize(np.ones((2, 3)))
        raw = generate_topology(8, topology="random", sparsity=0.3, seed=0)
        np.fill_diagonal(raw, -1.0)
        signed = stabilize(raw, iaa="low", sign=True, seed=0, use_cvxpy=False)
        assert signed.shape == (8, 8)
        # Optional cvxpy path falls back to NumPy when cvxpy is absent.
        fallback = stabilize(raw, iaa="high", seed=1, use_cvxpy=True)
        assert iaa(fallback) > 16.0

    def test_bulk_perturbation_noise_and_custom_p(self) -> None:
        A = generate_grn(5, seed=3)
        P = np.eye(5)
        data = simulate_bulk(A, snr_l_target=1.0, P=P, perturbation_noise=True, seed=3)
        assert data.F.shape == P.shape
        assert np.any(data.F != 0.0)
        np.testing.assert_allclose(data.Y, data.G @ (data.P + data.F) + data.E)

    def test_single_cell_validation_and_single_cluster(self) -> None:
        with pytest.raises(ValueError):
            dropout_probability(np.array([1.0]), disper=0.0)
        A = generate_grn(5, seed=4)
        sc = simulate_single_cell(A, n_clusts=1, replicates=2, seed=4)
        assert sc.Y.shape == (5, 10)
        with pytest.raises(ValueError):
            simulate_single_cell(A, n_clusts=0)

    def test_loader_parse_and_filter_edges(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text("{}")
        with pytest.raises(ValueError):
            parse_gs_json(bad)
        bad.write_text('{"obj_data": []}')
        with pytest.raises(ValueError):
            parse_gs_json(bad)

        loader = GsBenchmarkLoader(
            datasets_root=FIXTURES / "gs-datasets",
            networks_root=FIXTURES / "gs-networks",
            allow_download=False,
        )
        assert loader.list_dataset_files(size="N50") == []
        assert loader.list_dataset_files(snr="SNR100000") == []
        assert loader.list_dataset_files(snr=100.0) == []
        assert loader.list_dataset_files(topology="scalefree") == []
        nets = loader.load_networks()
        assert {n.topology for n in nets} >= {
            "random",
            "scalefree",
            "smallworld",
            "smallworld_scalefree",
        }

        # Network JSON without G falls back to -pinv(A).
        net_obj = parse_gs_json(NETWORK_RANDOM)
        del net_obj["G"]
        path = tmp_path / "network.json"
        path.write_text(__import__("json").dumps({"obj_data": net_obj}))
        loaded = load_network_file(path)
        np.testing.assert_allclose(loaded.G, static_gain(loaded.A))

        ds_obj = parse_gs_json(DATASET_SNR10)
        ds_obj.pop("F", None)
        ds_obj["dataset"] = "custom-no-snr-tag"
        ds_path = tmp_path / "dataset.json"
        ds_path.write_text(__import__("json").dumps({"obj_data": ds_obj}))
        ds = load_dataset_file(ds_path)
        assert ds.F.shape == ds.P.shape
        assert ds.snr_l == pytest.approx(0.01)
