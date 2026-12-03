"""The source format the method reads: a lesion segmentation dataset, one folder per scan.

```
<source>/
  meta.json                     # {"name": ..., "version": ..., "labels": [...]}
  scans.json                    # [{"scan_id", "split", "labels", "labels_to_object_idx"}, ...]
  <scan_id>/ct.nii.gz           # the CT, closest-canonical RAS
  <scan_id>/labels/<label>.nii.gz
```

A lesion label holds either one binary mask of all the lesions of its class, or the lesions indexed by value (the
indices listed in `labels_to_object_idx`); other labels (organ masks) are read only where a dataset's settings name
them. `lesioncompass convert` writes this format from the raw releases of LIDC-IDRI and AbdomenAtlas 3.0.
"""

import json
from pathlib import Path
from typing import Any

SPLITS = ("train", "val", "test")
META_FILENAME, SCANS_FILENAME = "meta.json", "scans.json"
VOLUME_FILENAME = "ct.nii.gz"


def read_meta(source_dir: Path) -> dict[str, Any]:
    return json.loads((source_dir / META_FILENAME).read_text())


def read_scans(source_dir: Path, splits_list: list[str] | tuple[str, ...] = SPLITS) -> list[dict[str, Any]]:
    """The scans of the given splits, in file order."""
    scans_list = json.loads((source_dir / SCANS_FILENAME).read_text())
    return [scan for scan in scans_list if scan.get("split") in splits_list]


def volume_path(source_dir: Path, scan_id: str) -> Path:
    return source_dir / scan_id / VOLUME_FILENAME


def labels_dir(source_dir: Path, scan_id: str) -> Path:
    return source_dir / scan_id / "labels"


def label_path(source_dir: Path, scan_id: str, label: str) -> Path:
    return labels_dir(source_dir, scan_id) / f"{label}.nii.gz"


def scan_labels(source_dir: Path, scan: dict[str, Any]) -> list[str]:
    """The scan's labels that have a mask on disk, in the order the scan lists them."""
    return [label for label in scan.get("labels") or [] if label_path(source_dir, scan["scan_id"], label).exists()]
