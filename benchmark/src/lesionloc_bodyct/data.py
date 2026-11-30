"""Read a dataset directory of the release (DATA_FORMAT.md) and check every file read against its manifest."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MANIFEST_FILENAME = "manifest.json"


class DataError(ValueError):
    """The data directory does not follow DATA_FORMAT.md, or a file differs from its manifest."""


@dataclass(frozen=True)
class Manifest:
    """What a dataset directory says of itself: its name, its version, and the SHA-256 of each of its files."""

    directory: Path
    dataset: str
    version: str
    split: str
    path_to_sha256: dict[str, str]

    def read_bytes(self, relative_path: str) -> bytes:
        """A file of the dataset directory, after checking it against the manifest."""
        expected = self.path_to_sha256.get(relative_path)
        if expected is None:
            raise DataError(f"{self.dataset}: {relative_path} is not listed in {MANIFEST_FILENAME}")
        path = self.directory / relative_path
        if not path.is_file():
            raise DataError(f"{self.dataset}: {relative_path} is missing")
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise DataError(f"{self.dataset}: {relative_path} differs from {MANIFEST_FILENAME} (corrupted or modified)")
        return payload

    def read_jsonl(self, relative_path: str) -> list[dict[str, Any]]:
        lines_list = self.read_bytes(relative_path).decode("utf-8").splitlines()
        return [json.loads(line) for line in lines_list if line.strip()]


def read_manifest(dataset_dir: Path) -> Manifest:
    path = dataset_dir / MANIFEST_FILENAME
    if not path.is_file():
        raise DataError(f"{dataset_dir} holds no {MANIFEST_FILENAME}: not a dataset directory of the release")
    record = json.loads(path.read_text())
    missing_list = [key for key in ("dataset", "version", "split", "files") if key not in record]
    if missing_list:
        raise DataError(f"{path} lacks {missing_list}")
    return Manifest(
        directory=dataset_dir,
        dataset=str(record["dataset"]),
        version=str(record["version"]),
        split=str(record["split"]),
        path_to_sha256={str(k): str(v) for k, v in record["files"].items()},
    )


def read_manifests(data_dir: Path, dataset_names_list: list[str] | None = None) -> list[Manifest]:
    """The manifests of the dataset directories under ``data_dir``, all of them or the ones named, by name."""
    manifests_list = [read_manifest(path.parent) for path in sorted(data_dir.glob(f"*/{MANIFEST_FILENAME}"))]
    if not manifests_list:
        raise DataError(f"no dataset directory under {data_dir} (each holds a {MANIFEST_FILENAME})")
    if dataset_names_list:
        name_to_manifest = {manifest.dataset: manifest for manifest in manifests_list}
        unknown_list = sorted(set(dataset_names_list) - set(name_to_manifest))
        if unknown_list:
            raise DataError(f"unknown datasets {unknown_list}; found {sorted(name_to_manifest)}")
        manifests_list = [name_to_manifest[name] for name in dataset_names_list]
    return manifests_list
