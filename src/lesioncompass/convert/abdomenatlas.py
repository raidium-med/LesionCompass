"""AbdomenAtlas 3.0 to the source format (App. B.1 of the paper).

The release (`AbdomenAtlas/AbdomenAtlas3.0Mini` on Hugging Face) splits its scans into IID train and test sets. The
test set is kept as the test split, and the train set drawn 85 / 15 into train and val. The release stores some CTs
twice, under two ids and in two orientations, and some copies are annotated more exhaustively than others. The
decisions shipped in `data/abdomenatlas_decisions.csv` (App. B.1) drop each train or val scan linked to a scan of a
later split and the extra copies of a CT within train or val, and give each scan kept the union of its copies' lesion
masks. They also drop the train and val scans whose lesion masks of two organs overlap, or whose lesion lies outside
its organ. A mask with the CT's shape but another affine is read on the CT's grid.

A scan's lesion masks are written binary, one per organ; the build splits them into lesions. The organ masks the
questions use to prove an organ in view are written beside them.

A case without a CT is skipped: since 10 December 2026 the release no longer distributes the CTs it maps to RSNA 2023
Abdominal Trauma Detection (`TrainTestIDS/IDMappings.csv`); the paper's dataset was built from an earlier revision
that held them.
"""

import csv
import logging
import random
from functools import partial
from pathlib import Path

import nibabel as nib
import numpy as np

from lesioncompass.convert.common import DATA_DIR, scan_id, to_ras
from lesioncompass.parallel import parallel_map
from lesioncompass.source import label_path, volume_path, write_scans

logger = logging.getLogger(__name__)

NAME = "AbdomenAtlas-3.0"
ID_NAME = "AbdomenAtlas"  # the dataset name the scan ids are hashed from
DECISIONS_CSV = DATA_DIR / "abdomenatlas_decisions.csv"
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

    test_ids_list, train_val_ids_list = ids("IID_test.csv"), ids("IID_train.csv")
    random.Random(0).shuffle(train_val_ids_list)
    cut = int(0.85 * len(train_val_ids_list))
    return {
        **dict.fromkeys(train_val_ids_list[:cut], "train"),
        **dict.fromkeys(train_val_ids_list[cut:], "val"),
        **dict.fromkeys(test_ids_list, "test"),
    }


def load_on_ct_grid(mask_path: Path, source_volume: nib.Nifti1Image) -> nib.Nifti1Image:
    """A mask reoriented to RAS. One with the CT's shape but another affine takes the CT's affine first: reoriented by
    its own, it would come out mirrored."""
    label_nii = nib.load(mask_path)
    if label_nii.shape == source_volume.shape and not np.allclose(label_nii.affine, source_volume.affine, atol=1e-3):
        label_nii = nib.Nifti1Image(np.asanyarray(label_nii.dataobj), source_volume.affine)
    return nib.as_closest_canonical(label_nii)


def _copy_lesion_on_grid(copy_dir: Path, label: str, reference: nib.Nifti1Image) -> np.ndarray:
    """A copy's lesion mask on the grid of the scan it duplicates, voxel for voxel; empty if the copy lacks it."""
    mask_path = copy_dir / "segmentations" / f"{label}.nii.gz"
    if not mask_path.exists():
        return np.zeros(reference.shape, dtype=bool)
    copy_nii = load_on_ct_grid(mask_path, nib.load(copy_dir / "ct.nii.gz"))
    if copy_nii.shape != reference.shape or not np.allclose(
        copy_nii.affine[:3, :3], reference.affine[:3, :3], atol=1e-3
    ):
        raise ValueError(f"{copy_dir.name}/{label} is not on the grid of the scan it is declared a copy of")
    return np.asanyarray(copy_nii.dataobj) > 0


def _convert_case(case: str, split: str, copies_list: list[str], raw_dir: Path, source_dir: Path) -> dict[str, str]:
    case_dir = raw_dir / case
    for folder in (case_dir, *(raw_dir / copy for copy in copies_list)):
        if not (folder / "segmentations").is_dir():
            raise FileNotFoundError(f"{folder / 'segmentations'} missing: extract the masks into the CTs' folders")
    identifier = scan_id(ID_NAME, case)
    (source_dir / identifier).mkdir(parents=True, exist_ok=True)
    source_volume = nib.load(case_dir / "ct.nii.gz")
    nib.save(to_ras(source_volume, np.int16), volume_path(source_dir, identifier))
    output_volume = nib.load(volume_path(source_dir, identifier))
    for label in (*LESION_LABELS, *ORGAN_LABELS):
        mask_path = case_dir / "segmentations" / f"{label}.nii.gz"
        if mask_path.exists():
            label_nii = load_on_ct_grid(mask_path, source_volume)
            data = np.asanyarray(label_nii.dataobj) > 0
            affine, header = label_nii.affine, label_nii.header
        else:
            data = np.zeros(output_volume.shape, dtype=bool)
            affine, header = output_volume.affine, None
        if label in LESION_LABELS:
            for copy in copies_list:
                data |= _copy_lesion_on_grid(raw_dir / copy, label, output_volume)
        if not data.any():
            continue
        mask = nib.Nifti1Image(data.astype(np.uint8), affine, header, dtype=np.uint8)
        nib.save(mask, label_path(source_dir, identifier, label))
    return {"scan_id": identifier, "split": split}


def convert(raw_dir: Path, out_dir: Path, workers: int = 8, splits_dir: Path | None = None) -> None:
    """Write the source format of AbdomenAtlas 3.0 to ``out_dir/AbdomenAtlas-3.0`` from the release ``raw_dir``, one
    `BDMAP_*` folder per case (`ct.nii.gz`, `segmentations/`); ``splits_dir`` holds the release's `IID_train.csv` and
    `IID_test.csv` (default: `raw_dir/TrainTestIDS`)."""
    case_to_split = draw_splits(splits_dir or raw_dir / "TrainTestIDS")
    with DECISIONS_CSV.open(newline="") as file:
        decisions_list = list(csv.DictReader(file))
    for row in decisions_list:
        if case_to_split.get(row["bdmap_id"]) != row["split"]:
            raise ValueError(
                f"{row['bdmap_id']} is drawn into {case_to_split.get(row['bdmap_id'])}, not {row['split']}"
            )
        if row["action"] == "drop":
            del case_to_split[row["bdmap_id"]]
    case_to_copies = {
        row["bdmap_id"]: row["linked_bdmap_ids"].split() for row in decisions_list if row["action"] == "union"
    }
    case_to_has_ct = {case: (raw_dir / case / "ct.nii.gz").exists() for case in case_to_split}
    skipped_list = [case for case, has_ct in case_to_has_ct.items() if not has_ct]
    if skipped_list:
        logger.warning(f"{len(skipped_list)} cases have no ct.nii.gz and are skipped (e.g. {skipped_list[0]})")
    source_dir = out_dir / NAME
    source_dir.mkdir(parents=True, exist_ok=True)
    cases_list = [case for case, has_ct in case_to_has_ct.items() if has_ct]
    splits_list = [case_to_split[case] for case in cases_list]
    copies_lists = [case_to_copies.get(case, []) for case in cases_list]
    worker = partial(_convert_case, raw_dir=raw_dir, source_dir=source_dir)
    scans_list = parallel_map(worker, cases_list, splits_list, copies_lists, workers=workers, desc=NAME)
    write_scans(source_dir, scans_list)
