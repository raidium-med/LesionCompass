"""The source format the method reads: a lesion segmentation dataset, one folder per scan.

```
<source>/                       # named after the dataset: `configs/<name>.yaml` is its overlay
  scans.csv                     # scan_id,split
  <scan_id>/ct.nii.gz           # the CT, closest-canonical RAS
  <scan_id>/<label>.nii.gz      # one mask per label the scan has, none for an empty one
```

A lesion class's mask holds its lesions, binary, or one value per lesion when the overlay says so
(`keep_source_instances`); other labels (organ masks) are read only where a dataset's settings name them.
`lesioncompass convert` writes this format from the raw releases of LIDC-IDRI and AbdomenAtlas 3.0.
"""

import csv
from pathlib import Path

SPLITS = ("train", "val", "test")
SCANS_FILENAME = "scans.csv"
VOLUME_FILENAME = "ct.nii.gz"
MASK_SUFFIX = ".nii.gz"


def dataset_name(source_dir: Path) -> str:
    """The source folder's name as the path writes it, ``..`` undone: a link to a folder is named after the link."""
    parts_list: list[str] = []
    for part in source_dir.absolute().parts:
        parts_list = parts_list[:-1] if part == ".." else [*parts_list, part]
    return parts_list[-1]


def read_scans(source_dir: Path) -> list[dict[str, str]]:
    """The scans of the three splits, in file order."""
    with (source_dir / SCANS_FILENAME).open(newline="") as file:
        return [scan for scan in csv.DictReader(file) if scan["split"] in SPLITS]


def write_scans(source_dir: Path, scans_list: list[dict[str, str]]) -> None:
    with (source_dir / SCANS_FILENAME).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["scan_id", "split"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(scans_list)


def volume_path(source_dir: Path, scan_id: str) -> Path:
    return source_dir / scan_id / VOLUME_FILENAME


def label_path(source_dir: Path, scan_id: str, label: str) -> Path:
    return source_dir / scan_id / f"{label}{MASK_SUFFIX}"


def scan_labels(source_dir: Path, scan_id: str) -> list[str]:
    """The scan's labels, its masks' names, in alphabetical order."""
    return sorted(
        path.name.removesuffix(MASK_SUFFIX)
        for path in (source_dir / scan_id).glob(f"*{MASK_SUFFIX}")
        if path.name != VOLUME_FILENAME
    )
