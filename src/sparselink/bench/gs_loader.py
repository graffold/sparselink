"""Held-out Bitbucket GeneSPIDER benchmark loader.

Loads ``sonnhammergrni/gs-datasets`` and ``sonnhammergrni/gs-networks``
JSON files (``{"obj_data": {...}}``). These suites are **held-out
evaluation benchmarks** and must never be mixed into synthetic training
streams.

Pinned commits
--------------
* gs-datasets: ``d2047430263f5ffe473525c74b4318f723c23b0e``
* gs-networks: ``0b3a66e67d776eadaa5d68667ad9c8fbac12ef85``
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from sparselink.bench.genespider import SNR_TAG_TO_SNR_L, iaa, static_gain

GS_DATASETS_COMMIT = "d2047430263f5ffe473525c74b4318f723c23b0e"
GS_NETWORKS_COMMIT = "0b3a66e67d776eadaa5d68667ad9c8fbac12ef85"
GS_DATASETS_REPO = "gs-datasets"
GS_NETWORKS_REPO = "gs-networks"
BITBUCKET_RAW = "https://bitbucket.org/sonnhammergrni/{repo}/raw/{commit}/{path}"
BITBUCKET_API = "https://api.bitbucket.org/2.0/repositories/sonnhammergrni/{repo}/src/{commit}/{path}"

HELD_OUT = True  # public marker: this loader is evaluation-only

_SIZE_RE = re.compile(r"N(10|50|100)")
_SNR_RE = re.compile(r"SNR(\d+)")
_TOPOLOGY_RE = re.compile(r"(smallworld_scalefree|smallworld|scalefree|random)")
_NETWORK_ID_RE = re.compile(r"ID(\d+)")

__all__ = [
    "GS_DATASETS_COMMIT",
    "GS_NETWORKS_COMMIT",
    "HELD_OUT",
    "HeldOutDataset",
    "HeldOutNetwork",
    "parse_gs_json",
    "load_dataset_file",
    "load_network_file",
    "GsBenchmarkLoader",
]


@dataclass
class HeldOutNetwork:
    """A gs-networks record. Evaluation only."""

    name: str
    A: npt.NDArray[np.floating]
    G: npt.NDArray[np.floating]
    n_nodes: int
    topology: str
    iaa: float
    path: str
    held_out: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HeldOutDataset:
    """A gs-datasets record. Evaluation only."""

    name: str
    network_name: str
    Y: npt.NDArray[np.floating]
    P: npt.NDArray[np.floating]
    E: npt.NDArray[np.floating]
    F: npt.NDArray[np.floating]
    n_nodes: int
    n_experiments: int
    snr_tag: str
    snr_l: float
    lambda_: float
    path: str
    held_out: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


def parse_gs_json(path: str | Path) -> dict[str, Any]:
    """Parse a GeneSPIDER JSON file and return ``obj_data``."""
    payload = json.loads(Path(path).read_text())
    if "obj_data" not in payload:
        raise ValueError(f"{path} is missing 'obj_data'")
    obj = payload["obj_data"]
    if not isinstance(obj, dict):
        raise ValueError(f"{path} obj_data must be an object")
    return obj


def _as_array(value: Any) -> npt.NDArray[np.floating]:
    return np.asarray(value, dtype=float)


def load_network_file(path: str | Path, topology: str | None = None) -> HeldOutNetwork:
    """Load one gs-networks JSON file."""
    path = Path(path)
    obj = parse_gs_json(path)
    A = _as_array(obj["A"])
    G = _as_array(obj["G"]) if "G" in obj else static_gain(A)
    name = str(obj.get("network", path.stem))
    topo = topology or _infer_topology(str(path), name)
    n_nodes = int(obj["N"]) if obj.get("N") is not None else int(A.shape[0])
    return HeldOutNetwork(
        name=name,
        A=A,
        G=G,
        n_nodes=n_nodes,
        topology=topo,
        iaa=iaa(A),
        path=str(path),
        metadata={"description": obj.get("description", ""), "held_out": True},
    )


def load_dataset_file(path: str | Path) -> HeldOutDataset:
    """Load one gs-datasets JSON file."""
    path = Path(path)
    obj = parse_gs_json(path)
    Y = _as_array(obj["Y"])
    P = _as_array(obj["P"])
    E = _as_array(obj["E"])
    F = _as_array(obj["F"]) if "F" in obj else np.zeros_like(P)
    name = str(obj.get("dataset", path.stem))
    snr_tag, snr_l = _infer_snr(name, obj)
    lam = obj.get("lambda", [0.0])
    lambda_ = float(lam[0] if isinstance(lam, list) else lam)
    return HeldOutDataset(
        name=name,
        network_name=str(obj.get("network", "")),
        Y=Y,
        P=P,
        E=E,
        F=F,
        n_nodes=int(obj["N"]) if obj.get("N") is not None else int(Y.shape[0]),
        n_experiments=int(obj["M"]) if obj.get("M") is not None else int(Y.shape[1]),
        snr_tag=snr_tag,
        snr_l=float(obj.get("SNR_L", snr_l)),
        lambda_=lambda_,
        path=str(path),
        metadata={"held_out": True, "SNR_L_file": obj.get("SNR_L")},
    )


def _infer_topology(path: str, name: str) -> str:
    for text in (path, name):
        match = _TOPOLOGY_RE.search(text)
        if match:
            return match.group(1)
    return "unknown"


def _infer_snr(name: str, obj: dict[str, Any]) -> tuple[str, float]:
    match = _SNR_RE.search(name)
    tag = f"SNR{match.group(1)}" if match else ""
    if tag in SNR_TAG_TO_SNR_L:
        return tag, SNR_TAG_TO_SNR_L[tag]
    if "SNR_L" in obj:
        return tag or "SNR_L", float(obj["SNR_L"])
    return tag, float("nan")


def _matches_size(text: str, size: str | int | None) -> bool:
    if size is None:
        return True
    n = int(str(size).lstrip("Nn"))
    # Token boundaries so ``N10`` does not match ``N100``.
    pattern = re.compile(rf"(?:^|[^0-9])N{n}(?:[^0-9]|$)")
    return bool(pattern.search(text.replace("\\", "/")))


def _matches_topology(text: str, topology: str | None) -> bool:
    if topology is None:
        return True
    inferred = _infer_topology(text, text)
    return inferred == topology


def _matches_snr(name: str, snr: str | float | None) -> bool:
    if snr is None:
        return True
    if isinstance(snr, str):
        tag = snr if snr.startswith("SNR") else f"SNR{snr}"
        return f"-{tag}-" in name or name.endswith(tag) or f"{tag}-" in name
    # numeric SNR_L
    for tag, value in SNR_TAG_TO_SNR_L.items():
        if abs(value - float(snr)) < 1e-12:
            return _matches_snr(name, tag)
    return False


class GsBenchmarkLoader:
    """Held-out loader for gs-datasets and gs-networks.

    Parameters
    ----------
    datasets_root, networks_root:
        Local directories with the Bitbucket layout. When omitted, files
        are cached under ``cache_dir`` (default ``.gs_cache``).
    allow_download:
        If True, missing files may be fetched from the pinned Bitbucket
        commits. Tests should pass local fixture roots and leave this
        False.
    """

    held_out = True

    def __init__(
        self,
        datasets_root: str | Path | None = None,
        networks_root: str | Path | None = None,
        cache_dir: str | Path = ".gs_cache",
        allow_download: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.datasets_root = (
            Path(datasets_root)
            if datasets_root is not None
            else self.cache_dir / GS_DATASETS_REPO
        )
        self.networks_root = (
            Path(networks_root)
            if networks_root is not None
            else self.cache_dir / GS_NETWORKS_REPO
        )
        self.allow_download = allow_download

    def list_dataset_files(
        self,
        size: str | int | None = None,
        topology: str | None = None,
        snr: str | float | None = None,
    ) -> list[Path]:
        """List held-out dataset JSON files matching optional filters."""
        self._ensure_local(GS_DATASETS_REPO, self.datasets_root)
        files = sorted(self.datasets_root.rglob("*.json"))
        selected: list[Path] = []
        for path in files:
            rel = str(path.relative_to(self.datasets_root))
            if not _matches_size(rel + path.name, size):
                continue
            if not _matches_snr(path.name, snr):
                continue
            if topology is not None:
                ds = load_dataset_file(path)
                if _infer_topology(ds.network_name, ds.network_name) != topology:
                    continue
            selected.append(path)
        return selected

    def list_network_files(
        self,
        size: str | int | None = None,
        topology: str | None = None,
    ) -> list[Path]:
        """List held-out network JSON files matching optional filters."""
        self._ensure_local(GS_NETWORKS_REPO, self.networks_root)
        files = sorted(self.networks_root.rglob("*.json"))
        selected: list[Path] = []
        for path in files:
            rel = str(path.relative_to(self.networks_root)).replace("\\", "/")
            blob = f"{rel} {path.name}"
            if not _matches_size(blob, size):
                continue
            if not _matches_topology(blob, topology):
                continue
            selected.append(path)
        return selected

    def load_datasets(
        self,
        size: str | int | None = None,
        topology: str | None = None,
        snr: str | float | None = None,
    ) -> list[HeldOutDataset]:
        """Load held-out datasets. Never use the result as training data."""
        return [
            load_dataset_file(p) for p in self.list_dataset_files(size, topology, snr)
        ]

    def load_networks(
        self,
        size: str | int | None = None,
        topology: str | None = None,
    ) -> list[HeldOutNetwork]:
        """Load held-out networks. Never use the result as training data."""
        loaded: list[HeldOutNetwork] = []
        for path in self.list_network_files(size, topology):
            rel = str(path.relative_to(self.networks_root)).replace("\\", "/")
            topo = topology or _infer_topology(rel, path.name)
            loaded.append(load_network_file(path, topology=topo))
        return loaded

    def _ensure_local(self, repo: str, root: Path) -> None:
        if root.exists() and any(root.rglob("*.json")):
            return
        if not self.allow_download:
            raise FileNotFoundError(
                f"Held-out {repo} files not found under {root}. "
                "Pass a local root or set allow_download=True."
            )
        self._download_repo(repo, root)

    def _download_repo(self, repo: str, root: Path) -> None:
        commit = GS_DATASETS_COMMIT if repo == GS_DATASETS_REPO else GS_NETWORKS_COMMIT
        root.mkdir(parents=True, exist_ok=True)
        for rel in _list_remote_json(repo, commit):
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                continue
            url = BITBUCKET_RAW.format(repo=repo, commit=commit, path=rel)
            _download(url, dest)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            dest.write_bytes(resp.read())
    except urllib.error.URLError as exc:
        raise RuntimeError(f"failed to download {url}") from exc


def _list_remote_json(repo: str, commit: str, prefix: str = "") -> Iterable[str]:
    """Recursively list JSON paths in a Bitbucket repo at a pinned commit."""
    url = BITBUCKET_API.format(repo=repo, commit=commit, path=prefix)
    paths: list[str] = []
    while url:
        with urllib.request.urlopen(url, timeout=60) as resp:
            payload = json.loads(resp.read().decode())
        for item in payload.get("values", []):
            path = str(item["path"])
            kind = item.get("type")
            if kind == "commit_directory":
                paths.extend(_list_remote_json(repo, commit, path + "/"))
            elif path.endswith(".json"):
                paths.append(path)
        url = payload.get("next")
    return paths
