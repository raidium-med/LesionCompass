"""AbdomenAtlas 3.0 to the source format (App. B.1 of the paper).

The release (`AbdomenAtlas/AbdomenAtlas3.0Mini` on Hugging Face) splits its scans into IID train and test sets. The
test set is kept as the test split, and the train set drawn 85 / 15 into train and val. The release stores some CTs
twice, under two ids and in two orientations, and some copies are annotated more exhaustively than others: the
decisions of `lesioncompass audit abdomenatlas` (`data/abdomenatlas_decisions.csv`) drop from train and val the scans
linked to a scan of another split and the extra copies within a split, and give each scan kept the union of its
copies' lesion masks. They also drop the train and val scans whose lesion masks of two organs overlap, or whose
lesion lies outside its organ. A mask on the CT's voxel grid whose header flips an axis against the CT's is read on
the CT's grid.

A scan's lesion masks are written binary, one per organ; the build splits them into lesions. The organ masks the
questions use to prove an organ in view are written beside them.
"""

import csv
import logging
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel.orientations import io_orientation
from tqdm import tqdm

from lesioncompass.convert.common import DATA_DIR, scan_id, to_ras, write_source

logger = logging.getLogger(__name__)

NAME = "AbdomenAtlas-3.0"
ID_NAME = "AbdomenAtlas"  # the dataset name the scan ids are drawn from
DECISIONS_CSV = DATA_DIR / "abdomenatlas_decisions.csv"
# In the order the paper's dataset was built in: the lesion classes' order sets the lesion ids of a scan.
LESION_LABELS = ("liver_lesion", "kidney_lesion", "colon_lesion", "pancreatic_lesion")
ORGAN_LABELS = (
    "liver",
    *(f"liver_segment_{index}" for index in range(1, 9)),
    "kidney_left",
    "kidney_right",
    "pancreas",
    "colon",
)


def draw_splits(splits_dir: Path) -> dict[str, str]:
    """BDMAP ID -> split: the IID test as test, the IID train drawn 85 / 15 into train / val."""

    def ids(name: str) -> list[str]:
        with (splits_dir / name).open(newline="") as file:
            return [row["BDMAP ID"] for row in csv.DictReader(file)]

    test_ids, train_val_ids = ids("IID_test.csv"), ids("IID_train.csv")
    random.Random(0).shuffle(train_val_ids)
    cut = int(0.85 * len(train_val_ids))
    return {
        **dict.fromkeys(train_val_ids[:cut], "train"),
        **dict.fromkeys(train_val_ids[cut:], "val"),
        **dict.fromkeys(test_ids, "test"),
    }


def read_decisions(decisions_csv: Path) -> list[dict[str, str]]:
    with decisions_csv.open(newline="") as file:
        return list(csv.DictReader(file))


def load_on_ct_grid(label_path: Path, source_volume: nib.Nifti1Image) -> nib.Nifti1Image:
    """A mask reoriented to RAS. One on the CT's voxel grid whose header differs takes the CT's header first: reoriented
    by its own, it would come out mirrored."""
    label_nii = nib.load(label_path)
    if label_nii.shape == source_volume.shape and not np.allclose(label_nii.affine, source_volume.affine, atol=1e-3):
        label_nii = nib.Nifti1Image(np.asanyarray(label_nii.dataobj), source_volume.affine)
    return label_nii.as_reoriented(io_orientation(label_nii.affine))


def _copy_lesion_on_grid(copy_dir: Path, label: str, reference: nib.Nifti1Image) -> np.ndarray:
    """A copy's lesion mask on the grid of the scan it duplicates, voxel for voxel; empty if the copy lacks it."""
    label_path = copy_dir / "segmentations" / f"{label}.nii.gz"
    if not label_path.exists():
        return np.zeros(reference.shape, dtype=bool)
    copy_nii = load_on_ct_grid(label_path, nib.load(copy_dir / "ct.nii.gz"))
    if copy_nii.shape != reference.shape or not np.allclose(
        copy_nii.affine[:3, :3], reference.affine[:3, :3], atol=1e-3
    ):
        raise ValueError(f"{copy_dir.name}/{label} is not on the grid of the scan it is declared a copy of")
    return np.asanyarray(copy_nii.dataobj) > 0


def _convert_case(case: str, split: str, copies: list[str], raw_dir: Path, out_dir: Path) -> dict[str, Any]:
    case_dir = raw_dir / case
    identifier = scan_id(ID_NAME, case)
    scan_dir = out_dir / identifier
    (scan_dir / "labels").mkdir(parents=True, exist_ok=True)
    source_volume = nib.load(case_dir / "ct.nii.gz")
    ct = to_ras(source_volume, np.int16)
    nib.save(ct, scan_dir / "ct.nii.gz")
    output_volume = nib.load(scan_dir / "ct.nii.gz")
    labels_list = []
    for label in (*LESION_LABELS, *ORGAN_LABELS):
        label_path = case_dir / "segmentations" / f"{label}.nii.gz"
        if label_path.exists():
            label_nii = load_on_ct_grid(label_path, source_volume)
            data = np.asanyarray(label_nii.dataobj) > 0
            affine, header = label_nii.affine, label_nii.header
        else:
            data = np.zeros(output_volume.shape, dtype=bool)
            affine, header = output_volume.affine, None
        if label in LESION_LABELS:
            for copy in copies:
                data |= _copy_lesion_on_grid(raw_dir / copy, label, output_volume)
        if not data.any():
            continue
        mask = nib.Nifti1Image(data.astype(np.uint8), affine, header)
        mask.set_data_dtype(np.uint8)
        nib.save(mask, scan_dir / "labels" / f"{label}.nii.gz")
        labels_list.append(label)
    return {"scan_id": identifier, "split": split, "labels": labels_list, "labels_to_object_idx": {}}


def convert(
    raw_dir: Path,
    out_dir: Path,
    workers: int = 8,
    decisions_csv: Path | None = None,
    splits_dir: Path | None = None,
) -> None:
    """Write the source format of AbdomenAtlas 3.0 to ``out_dir`` from the release ``raw_dir``, one `BDMAP_*` folder
    per case (`ct.nii.gz`, `segmentations/`); ``splits_dir`` holds the release's `IID_train.csv` and `IID_test.csv`
    (default: `raw_dir/TrainTestIDS`)."""
    case_to_split = draw_splits(splits_dir or raw_dir / "TrainTestIDS")
    decisions = read_decisions(decisions_csv or DECISIONS_CSV)
    for row in decisions:
        if case_to_split.get(row["bdmap_id"]) != row["split"]:
            raise ValueError(
                f"{row['bdmap_id']} is drawn into {case_to_split.get(row['bdmap_id'])}, not {row['split']}"
            )
    for row in decisions:
        if row["action"] == "drop":
            del case_to_split[row["bdmap_id"]]
    case_to_copies = {row["bdmap_id"]: row["linked_bdmap_ids"].split() for row in decisions if row["action"] == "union"}
    out_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as executor:
        jobs = [
            executor.submit(_convert_case, case, split, case_to_copies.get(case, []), raw_dir, out_dir)
            for case, split in case_to_split.items()
        ]
        scans_list = [job.result() for job in tqdm(jobs, desc=NAME)]
    write_source(out_dir, NAME, "1.0.0", scans_list)
