"""The source format the method reads: a lesion segmentation dataset, one folder per scan.

```
<source>/                       # named after the dataset: `configs/<name>.yaml` is its overlay
  scans.csv                     # scan_id,split
  <scan_id>/ct.nii.gz           # the CT, closest-canonical RAS
  <scan_id>/<label>.nii.gz      # one mask per label the scan has, none for an empty one
```

A lesion class's mask holds its lesions, binary, or one value per lesion when the overlay says so
(`keep_source_instances`); other labels (organ masks) are read only where a dataset's settings name them.
`lesioncompass convert` writes this format from the raw releases of LIDC-IDRI and AbdomenAtlas 3.0, and the
converters and the build run their scans through `parallel_map`.
"""

import csv
import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from tqdm import tqdm

T = TypeVar("T")
SPLITS = ("train", "val", "test")
SCANS_FILENAME = "scans.csv"
VOLUME_FILENAME = "ct.nii.gz"
MASK_SUFFIX = ".nii.gz"


def dataset_name(source_dir: Path) -> str:
    return source_dir.resolve().name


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


def parallel_map(function: Callable[..., T], *items_lists: list[Any], workers: int, desc: str) -> list[T]:
    """``function`` over the items as ``map`` takes them, in ``workers`` spawned processes; the results in order."""
    total = len(items_lists[0])
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            return list(tqdm(executor.map(function, *items_lists, chunksize=1), total=total, desc=desc))
    return [function(*items) for items in tqdm(zip(*items_lists), total=total, desc=desc)]
