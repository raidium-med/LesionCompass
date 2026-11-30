"""Write tiny dataset directories in the release format (DATA_FORMAT.md) for the tests."""

import hashlib
import json
from pathlib import Path


def write_jsonl(path: Path, records_list: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records_list))


def write_manifest(dataset_dir: Path, dataset: str, version: str = "1.0.0") -> None:
    """The manifest of every file already in ``dataset_dir``."""
    files = {
        path.relative_to(dataset_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(dataset_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    manifest = {"dataset": dataset, "version": version, "split": "test", "counts": {}, "files": files}
    (dataset_dir / "manifest.json").write_text(json.dumps(manifest))
