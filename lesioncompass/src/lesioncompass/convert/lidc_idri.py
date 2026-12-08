"""LIDC-IDRI to the source format (App. B.1 of the paper).

Each scan comes with the outlines of up to four readers, which pylidc matches into nodules (`cluster_annotations`).
Every nodule one reader or more outlined is kept -- LIDC-IDRI's readers outlined the nodules of 3 mm or more -- and
its mask holds the voxels that at least half of the readers who marked it outlined (`consensus`, level 0.5). The
nodules are indexed in one mask per scan, 1, 2, ... in pylidc's order; a scan without a nodule has none.

One scan per patient, and the patients split 80 / 10 / 10 at random. The draw cannot be redone (it ran in parallel
processes), so the split ships as `data/lidc_idri_split.csv`: patient, series and split of the 981 scans converted
for the paper, 850 of which hold a nodule.

Known deviation, kept so that the dataset is the paper's: each nodule is written as its whole bounding box,
``mask[box] = nodule * index``, so the zeros of a later nodule's box erase the part of an earlier nodule lying in it.
Six nodules of LesionLoc-BodyCT lose voxels this way, three of them most of their voxels, all in the training split;
one test nodule loses a single voxel.

Needs the `lidc` extra (pylidc, dcm2niix).
"""

import configparser
import csv
import importlib
import logging
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from tqdm import tqdm

from lesioncompass.convert.common import DATA_DIR, scan_id, to_ras
from lesioncompass.source import label_path, volume_path, write_scans

logger = logging.getLogger(__name__)

NAME = "LIDC-IDRI"
SPLIT_CSV = DATA_DIR / "lidc_idri_split.csv"
LABEL = "lesions"


def _pylidc(raw_dir: Path) -> Any:
    """pylidc 0.2.3, its last release, reading the DICOM files of ``raw_dir`` rather than those its configuration file
    names. It still uses names Python 3.12 and NumPy 1.24 removed: `configparser.SafeConfigParser`, and `np.int`,
    `np.float` and `np.bool`, which were the built-in types; they are put back as they were."""
    if not hasattr(configparser, "SafeConfigParser"):
        configparser.SafeConfigParser = configparser.ConfigParser
    for name, builtin in (("int", int), ("float", float), ("bool", bool)):
        if name not in np.__dict__:
            setattr(np, name, builtin)
    import pylidc

    # `pylidc.Scan` is the class; its module is what looks the path up.
    scan_module = importlib.import_module("pylidc.Scan")
    scan_module._get_dicom_file_path_from_config_file = lambda: str(raw_dir / "LIDC-IDRI")
    return pylidc


def _series_dirs(raw_dir: Path) -> dict[str, Path]:
    """Series UID -> its DICOM folder, from the download's `metadata.csv`.

    Read by position from both ends: the release writes some file sizes with an unquoted comma ("6,91 MB"), which
    shifts the columns in the middle.
    """
    with (raw_dir / "metadata.csv").open(newline="") as file:
        rows = list(csv.reader(file))
    return {row[0]: raw_dir / row[-2].removeprefix("./") for row in rows[1:] if row}


def _nodule_mask(scan: Any, ct: nib.Nifti1Image) -> np.ndarray | None:
    """The scan's nodules indexed in one mask on the grid of ``ct``, or None when pylidc's volume is not the CT's."""
    from pylidc.utils import consensus

    volume = np.flip(scan.to_volume(), axis=(0, 1)).transpose((1, 0, 2))
    if ct.shape != volume.shape or not (np.asanyarray(ct.dataobj) == volume).all():
        return None
    mask = np.zeros((ct.shape[1], ct.shape[0], ct.shape[2]), dtype=np.int16)
    for index, annotations in enumerate(scan.cluster_annotations(), 1):
        nodule, box, _ = consensus(annotations, clevel=0.5)
        mask[box] = nodule * index  # the whole box: see the module's docstring
    return np.flip(mask, axis=(0, 1)).transpose((1, 0, 2))


def _convert_patient(
    row: dict[str, str], raw_dir: Path, series_dirs: dict[str, Path], source_dir: Path
) -> dict[str, str] | None:
    pl = _pylidc(raw_dir)
    patient, series = row["patient_id"], row["series_instance_uid"]
    identifier = scan_id(NAME, patient)
    scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == series).first()
    if scan is None or series not in series_dirs:
        logger.warning(f"{patient}: series {series} not found")
        return None
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            ["dcm2niix", "-z", "y", "-f", "ct", "-o", tmp, str(series_dirs[series])], capture_output=True, check=False
        )
        raw_path = Path(tmp) / "ct.nii.gz"
        if not raw_path.exists():
            logger.warning(f"{patient}: dcm2niix wrote no volume")
            return None
        raw = nib.load(raw_path)
        ct = raw.as_reoriented(nib.io_orientation(raw.affine))
        mask = _nodule_mask(scan, ct)
        if mask is None:
            logger.warning(f"{patient}: the CT differs from pylidc's volume")
            return None
        labels = nib.Nifti1Image(mask.astype(np.uint8), ct.affine, dtype=np.uint8, header=ct.header)
        labels = labels.as_reoriented(nib.io_orientation(labels.affine))
        labels.set_data_dtype(np.uint8)
        (source_dir / identifier).mkdir(parents=True, exist_ok=True)
        nib.save(to_ras(raw, np.int16), volume_path(source_dir, identifier))
        labels = to_ras(labels, np.uint8)
        if np.asanyarray(labels.dataobj).any():
            nib.save(labels, label_path(source_dir, identifier, LABEL))
    return {"scan_id": identifier, "split": row["split"]}


def convert(raw_dir: Path, out_dir: Path, workers: int = 8, split_csv: Path = SPLIT_CSV) -> None:
    """Write the source format of LIDC-IDRI to ``out_dir/LIDC-IDRI`` from the TCIA download ``raw_dir`` (its
    `metadata.csv` and `LIDC-IDRI/` folder)."""
    with split_csv.open(newline="") as file:
        rows_list = list(csv.DictReader(file))
    series_dirs = _series_dirs(raw_dir)
    source_dir = out_dir / NAME
    source_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as executor:
        jobs = [executor.submit(_convert_patient, row, raw_dir, series_dirs, source_dir) for row in rows_list]
        scans_list = [job.result() for job in tqdm(jobs, desc=NAME)]
    kept_list = [scan for scan in scans_list if scan is not None]
    if len(kept_list) < len(rows_list):
        logger.warning(f"{len(rows_list) - len(kept_list)} of {len(rows_list)} patients could not be converted")
    write_scans(source_dir, kept_list)
