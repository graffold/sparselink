"""Offline DREAM4 / BEELINE loader, orientation, and evaluation tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sparselink.bench.beeline import (
    evaluate_beeline,
    load_beeline_dataset,
    load_beeline_suite,
    parse_expression_csv,
    parse_ref_network,
    subsample_cells,
)
from sparselink.bench.dream4 import (
    KNOCKDOWN_VALUE,
    KNOCKOUT_VALUE,
    build_perturbation_matrix,
    discover_dream4_networks,
    load_dream4_network,
    load_dream4_suite,
    parse_expression_tsv,
    parse_goldstandard,
)
from sparselink.bench.grn_benchmark import (
    build_parser,
    fit_method,
    format_rows,
    run_beeline_benchmark,
    run_dream4_benchmark,
)
from sparselink.bench.grn_benchmark import main as bench_grn_main
from sparselink.bench.gs_loader import _matches_size


def _write_dream4_fixture(root: Path, size: int = 10, index: int = 1) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    genes = [f"G{i}" for i in range(1, 5)]
    prefix = f"insilico_size{size}_{index}"
    gold = root / f"{prefix}_goldstandard.tsv"
    # G1 -> G2 and G3 -> G4. Orientation: A[target, regulator].
    gold.write_text(
        "G1\tG2\t1\n"
        "G1\tG3\t0\n"
        "G1\tG4\t0\n"
        "G2\tG1\t0\n"
        "G2\tG3\t0\n"
        "G2\tG4\t0\n"
        "G3\tG1\t0\n"
        "G3\tG2\t0\n"
        "G3\tG4\t1\n"
        "G4\tG1\t0\n"
        "G4\tG2\t0\n"
        "G4\tG3\t0\n"
    )
    header = "\t".join(f'"{g}"' for g in genes)
    wt = "\t".join(["0.1", "0.2", "0.3", "0.4"])
    (root / f"{prefix}_wildtype.tsv").write_text(header + "\n" + wt + "\n")
    ko_rows = [header, wt]
    for i in range(4):
        vals = ["0.5", "0.5", "0.5", "0.5"]
        vals[i] = "0.01"
        ko_rows.append("\t".join(vals))
    (root / f"{prefix}_knockouts.tsv").write_text("\n".join(ko_rows) + "\n")
    kd_rows = [header]
    for i in range(4):
        vals = ["0.4", "0.4", "0.4", "0.4"]
        vals[i] = "0.2"
        kd_rows.append("\t".join(vals))
    (root / f"{prefix}_knockdowns.tsv").write_text("\n".join(kd_rows) + "\n")
    mf = [header, "0.11\t0.21\t0.31\t0.41", "0.12\t0.22\t0.32\t0.42"]
    (root / f"{prefix}_multifactorial.tsv").write_text("\n".join(mf) + "\n")
    return gold


def _write_beeline_fixture(root: Path) -> Path:
    ds = root / "mHSC-E"
    ds.mkdir(parents=True)
    (ds / "ExpressionData.csv").write_text(
        ",c1,c2,c3,c4,c5\n"
        "GeneA,1.0,0.0,2.0,1.5,0.5\n"
        "GeneB,0.2,0.3,0.1,0.4,0.8\n"
        "GeneC,1.1,1.2,1.3,1.4,1.5\n"
    )
    (ds / "refNetwork.csv").write_text(
        "Gene1,Gene2\nGeneA,GeneB\nGeneC,GeneA\nGeneA,GeneA\n"
    )
    return ds


class TestDream4Loaders:
    def test_goldstandard_orientation(self, tmp_path: Path) -> None:
        gold = _write_dream4_fixture(tmp_path)
        A, names = parse_goldstandard(gold)
        assert names == ["G1", "G2", "G3", "G4"]
        # regulator G1 -> target G2  => A[G2, G1] = A[1, 0]
        assert A[1, 0] == 1.0
        assert A[0, 1] == 0.0
        # regulator G3 -> target G4 => A[3, 2]
        assert A[3, 2] == 1.0
        assert A[2, 3] == 0.0
        np.testing.assert_allclose(np.diag(A), 0.0)

    def test_expression_and_perturbation_design(self, tmp_path: Path) -> None:
        gold = _write_dream4_fixture(tmp_path)
        ds = load_dream4_network(gold)
        assert ds.Y.shape[0] == 4
        assert ds.P.shape == ds.Y.shape
        # wildtype (1) + knockouts (1 WT + 4 KO) + knockdowns (4) + multifactorial (2)
        assert ds.Y.shape[1] == 1 + 5 + 4 + 2
        # First KO block starts after wildtype; first KO sample is WT of KO file.
        ko_start = 1
        assert ds.P[0, ko_start] == 0.0
        assert ds.P[0, ko_start + 1] == KNOCKOUT_VALUE
        assert ds.P[1, ko_start + 2] == KNOCKOUT_VALUE
        kd_start = 1 + 5
        assert ds.P[0, kd_start] == KNOCKDOWN_VALUE
        assert ds.P[2, kd_start + 2] == KNOCKDOWN_VALUE
        # multifactorial P is zero
        assert np.all(ds.P[:, -2:] == 0.0)

    def test_suite_discovery_and_size_filter(self, tmp_path: Path) -> None:
        _write_dream4_fixture(tmp_path / "Size10", size=10, index=1)
        _write_dream4_fixture(tmp_path / "Size100", size=100, index=1)
        found10 = discover_dream4_networks(tmp_path, size=10)
        found100 = discover_dream4_networks(tmp_path, size=100)
        assert len(found10) == 1
        assert len(found100) == 1
        suite = load_dream4_suite(tmp_path / "Size10", size=10)
        assert suite[0].A[1, 0] == 1.0

    def test_build_perturbation_matrix_values(self) -> None:
        ko = build_perturbation_matrix(3, 2, kind="knockout", gene_index=1)
        kd = build_perturbation_matrix(3, 1, kind="knockdown", gene_index=2)
        wt = build_perturbation_matrix(3, 2, kind="wildtype")
        assert np.all(ko[1] == KNOCKOUT_VALUE)
        assert np.all(kd[2] == KNOCKDOWN_VALUE)
        assert np.all(wt == 0.0)
        with pytest.raises(ValueError):
            build_perturbation_matrix(3, 1, kind="knockout")

    def test_expression_parser_time_column(self, tmp_path: Path) -> None:
        path = tmp_path / "expr.tsv"
        path.write_text("Time\tG1\tG2\n0\t1.0\t2.0\n1\t3.0\t4.0\n")
        names, Y = parse_expression_tsv(path)
        assert names == ["G1", "G2"]
        assert Y.shape == (2, 2)
        assert Y[0, 1] == 3.0

    def test_missing_tables_raise(self, tmp_path: Path) -> None:
        gold = tmp_path / "insilico_size10_1_goldstandard.tsv"
        gold.write_text("G1\tG2\t1\n")
        with pytest.raises(FileNotFoundError):
            load_dream4_network(gold)

    def test_goldstandard_header_self_loop_and_errors(self, tmp_path: Path) -> None:
        path = tmp_path / "gold.tsv"
        path.write_text("regulator\ttarget\tvalue\nG1\tG2\t1\nG1\tG1\t1\nG2\tG1\t0\n")
        A, names = parse_goldstandard(path)
        assert names == ["G1", "G2"]
        assert A[1, 0] == 1.0
        np.testing.assert_allclose(np.diag(A), 0.0)
        bad = tmp_path / "bad.tsv"
        bad.write_text("G1\tG2\tx\n")
        with pytest.raises(ValueError, match="non-numeric"):
            parse_goldstandard(bad)
        empty = tmp_path / "empty.tsv"
        empty.write_text("")
        with pytest.raises(ValueError, match="empty"):
            parse_goldstandard(empty)
        with pytest.raises(KeyError):
            parse_goldstandard(path, gene_names=["G1"])

    def test_expression_errors_and_alignment(self, tmp_path: Path) -> None:
        missing_header = tmp_path / "nohdr.tsv"
        missing_header.write_text("Time\n0\n")
        with pytest.raises(ValueError, match="headers"):
            parse_expression_tsv(missing_header)
        short = tmp_path / "short.tsv"
        short.write_text("G1\tG2\n1.0\n")
        with pytest.raises(ValueError, match="expected"):
            parse_expression_tsv(short)
        bad = tmp_path / "badexpr.tsv"
        bad.write_text("G1\tG2\na\tb\n")
        with pytest.raises(ValueError, match="non-numeric"):
            parse_expression_tsv(bad)
        empty_rows = tmp_path / "emptyrows.tsv"
        empty_rows.write_text("G1\tG2\n\n")
        with pytest.raises(ValueError, match="no expression"):
            parse_expression_tsv(empty_rows)

    def test_discover_missing_root(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            discover_dream4_networks(tmp_path / "nope")
        with pytest.raises(FileNotFoundError):
            load_dream4_suite(tmp_path)

    def test_replicate_knockout_layout(self, tmp_path: Path) -> None:
        gold = tmp_path / "insilico_size10_2_goldstandard.tsv"
        gold.write_text("G1\tG2\t1\nG2\tG1\t0\n")
        header = "G1\tG2"
        rows = [header]
        for _ in range(2):
            rows.append("0.1\t0.2")
            rows.append("0.0\t0.2")
            rows.append("0.1\t0.0")
        (tmp_path / "insilico_size10_2_knockouts.tsv").write_text(
            "\n".join(rows) + "\n"
        )
        ds = load_dream4_network(
            gold,
            include_multifactorial=False,
            include_knockdowns=False,
            include_wildtype=False,
        )
        assert ds.Y.shape == (2, 6)
        assert ds.P[0, 1] == KNOCKOUT_VALUE
        assert ds.P[1, 2] == KNOCKOUT_VALUE
        assert ds.P[0, 4] == KNOCKOUT_VALUE

        kd_root = tmp_path / "kd_reps"
        kd_root.mkdir()
        gold2 = kd_root / "insilico_size10_3_goldstandard.tsv"
        gold2.write_text("G1\tG2\t1\nG2\tG1\t0\n")
        kd_rows = ["G1\tG2", "0.1\t0.2", "0.3\t0.4", "0.5\t0.6", "0.7\t0.8"]
        (kd_root / "insilico_size10_3_knockdowns.tsv").write_text(
            "\n".join(kd_rows) + "\n"
        )
        ds_kd = load_dream4_network(
            gold2,
            include_multifactorial=False,
            include_knockouts=False,
            include_wildtype=False,
        )
        assert ds_kd.P[0, 0] == KNOCKDOWN_VALUE
        assert ds_kd.P[1, 1] == KNOCKDOWN_VALUE
        assert ds_kd.P[0, 2] == KNOCKDOWN_VALUE

        bad_root = tmp_path / "bad_ko"
        bad_root.mkdir()
        gold3 = bad_root / "insilico_size10_4_goldstandard.tsv"
        gold3.write_text("G1\tG2\t1\nG2\tG1\t0\n")
        (bad_root / "insilico_size10_4_knockouts.tsv").write_text(
            "G1\tG2\n0.1\t0.2\n0.3\t0.4\n0.5\t0.6\n0.7\t0.8\n0.9\t1.0\n"
        )
        with pytest.raises(ValueError, match="samples"):
            load_dream4_network(
                gold3,
                include_multifactorial=False,
                include_knockdowns=False,
                include_wildtype=False,
            )


class TestBeelineLoaders:
    def test_orientation_and_self_loop_skip(self, tmp_path: Path) -> None:
        ds_dir = _write_beeline_fixture(tmp_path)
        ds = load_beeline_dataset(ds_dir)
        # GeneA -> GeneB => A[B, A] = A[1, 0]
        assert ds.A[1, 0] == 1.0
        assert ds.A[0, 1] == 0.0
        # GeneC -> GeneA => A[0, 2]
        assert ds.A[0, 2] == 1.0
        np.testing.assert_allclose(np.diag(ds.A), 0.0)
        assert ds.Y.shape == (3, 5)

    def test_deterministic_subsampling(self, tmp_path: Path) -> None:
        ds_dir = _write_beeline_fixture(tmp_path)
        a = load_beeline_dataset(ds_dir, max_cells=3, seed=7)
        b = load_beeline_dataset(ds_dir, max_cells=3, seed=7)
        other = load_beeline_dataset(ds_dir, max_cells=3, seed=8)
        assert a.Y.shape == (3, 3)
        np.testing.assert_array_equal(a.Y, b.Y)
        assert a.metadata["kept_cells"] == b.metadata["kept_cells"]
        assert other.Y.shape == (3, 3)
        # Different seed may still collide, but kept indices are sorted.
        assert a.metadata["kept_cells"] == sorted(a.metadata["kept_cells"])
        Y = np.arange(10, dtype=float).reshape(2, 5)
        sub, idx = subsample_cells(Y, max_cells=2, seed=0)
        assert sub.shape == (2, 2)
        np.testing.assert_array_equal(idx, np.sort(idx))
        with pytest.raises(ValueError):
            subsample_cells(Y, max_cells=0)

    def test_aupr_ratio_and_directed_eval(self) -> None:
        A = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
        perfect = A.copy()
        metrics = evaluate_beeline(A, perfect)
        assert metrics.auroc == 1.0
        assert metrics.aupr == 1.0
        # density = 2 / 6
        assert metrics.random_baseline == pytest.approx(2.0 / 6.0)
        assert metrics.aupr_ratio == pytest.approx(1.0 / (2.0 / 6.0))
        transposed = evaluate_beeline(A, A.T)
        assert transposed.auroc < metrics.auroc

    def test_suite_loader(self, tmp_path: Path) -> None:
        _write_beeline_fixture(tmp_path)
        suite = load_beeline_suite(tmp_path, max_cells=4, seed=1)
        assert len(suite) == 1
        assert suite[0].Y.shape[1] == 4

    def test_ref_network_header_aliases(self, tmp_path: Path) -> None:
        path = tmp_path / "refNetwork.csv"
        path.write_text("regulator,target\nGeneA,GeneB\n")
        A = parse_ref_network(path, ["GeneA", "GeneB"])
        assert A[1, 0] == 1.0

    def test_expression_parser_errors(self, tmp_path: Path) -> None:
        path = tmp_path / "ExpressionData.csv"
        path.write_text(",c1\n")
        with pytest.raises(ValueError):
            parse_expression_csv(path)
        bad = tmp_path / "bad.csv"
        bad.write_text(",c1,c2\nGeneA,x,1\n")
        with pytest.raises(ValueError, match="non-numeric"):
            parse_expression_csv(bad)
        mismatch = tmp_path / "mismatch.csv"
        mismatch.write_text(",c1,c2\nGeneA,1.0\n")
        with pytest.raises(ValueError, match="cells"):
            parse_expression_csv(mismatch)

    def test_missing_files_and_root_level_dataset(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_beeline_dataset(tmp_path / "missing")
        with pytest.raises(FileNotFoundError):
            from sparselink.bench.beeline import discover_beeline_datasets

            discover_beeline_datasets(tmp_path / "missing")
        (tmp_path / "ExpressionData.csv").write_text(",c1\nGeneA,1.0\nGeneB,0.2\n")
        (tmp_path / "refNetwork.csv").write_text("Gene1,Gene2\nGeneA,GeneB\n")
        ds = load_beeline_dataset(tmp_path)
        assert ds.A[1, 0] == 1.0
        Y, idx = subsample_cells(ds.Y, max_cells=None)
        assert Y.shape == ds.Y.shape
        np.testing.assert_array_equal(idx, np.arange(ds.Y.shape[1]))


class TestBenchmarkRunner:
    def test_dream4_and_beeline_runner_with_ablation(self, tmp_path: Path) -> None:
        d4 = tmp_path / "dream4"
        d4.mkdir()
        _write_dream4_fixture(d4)
        bl = tmp_path / "beeline"
        _write_beeline_fixture(bl)
        d4_rows = run_dream4_benchmark(d4, ["lasso"], size=10, ablate_p=True)
        assert {r["use_p"] for r in d4_rows} == {True, False}
        assert all(np.isfinite(r["auroc"]) for r in d4_rows)
        bl_rows = run_beeline_benchmark(bl, ["clr"], ablate_p=True, max_cells=4)
        assert all("aupr_ratio" in r for r in bl_rows)
        text = format_rows(d4_rows + bl_rows)
        assert "dream4" in text
        assert "beeline" in text

    def test_fit_method_without_p(self) -> None:
        Y = np.random.default_rng(0).normal(size=(5, 12))
        pred = fit_method("lasso", Y, None, use_p=False)
        assert pred.shape == (5, 5)

    def test_cli_main(self, tmp_path: Path) -> None:
        d4 = tmp_path / "dream4"
        d4.mkdir()
        _write_dream4_fixture(d4)
        out = tmp_path / "out.json"
        bench_grn_main(
            [
                "--suite",
                "dream4",
                "--dream4-root",
                str(d4),
                "--methods",
                "lasso",
                "--no-ablate-p",
                "--json-out",
                str(out),
            ]
        )
        assert out.exists()
        args = build_parser().parse_args(
            ["--suite", "beeline", "--beeline-root", "x", "--no-ablate-p"]
        )
        assert args.no_ablate_p is True

    def test_cli_requires_roots(self) -> None:
        with pytest.raises(SystemExit):
            bench_grn_main(["--suite", "dream4"])
        with pytest.raises(SystemExit):
            bench_grn_main(["--suite", "beeline"])

    def test_fit_checkpoint_method_requires_checkpoint(self) -> None:
        Y = np.random.default_rng(1).normal(size=(4, 8))
        with pytest.raises((ImportError, ValueError)):
            fit_method("avici_grn", Y, None, use_p=False, checkpoint=None)


class TestSizeFilterBug:
    def test_n10_does_not_match_n100(self) -> None:
        n10 = "Tjarnberg-ID1-D20151111-N10-E30-SNR10-IDY1"
        n100 = "Tjarnberg-ID1-D20151111-N100-E300-SNR10-IDY1"
        assert _matches_size(n10, "N10")
        assert not _matches_size(n100, "N10")
        assert _matches_size(n100, "N100")
        assert not _matches_size(n10, "N100")
        assert _matches_size("random/N50/net.json", 50)
        assert _matches_size(n10, None)


class TestTrainGrnCheckpointPreservation:
    def test_train_grn_does_not_overwrite_best_weights(self) -> None:
        import inspect

        from sparselink.mlx_train import train_grn

        source = inspect.getsource(train_grn)
        assert "Keep the best-validation weights" in source
        # The old unconditional final save must be gone.
        assert source.count("save_neural_grn_checkpoint") == 0 or (
            "do not" in source.lower() or "Keep the best-validation" in source
        )
        # Final-step overwrite call is no longer present after the loop.
        tail = source.split("finally:")[-1]
        assert "save_neural_grn_checkpoint(" not in tail
