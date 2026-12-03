"""What both converters share: the scan ids, the orientation, and writing the source format (`source.py`)."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel import funcs, orientations

from lesioncompass.source import META_FILENAME, SCANS_FILENAME

logger = logging.getLogger(__name__)
DATA_DIR = Path(__file__).parent / "data"


def scan_id(dataset_name: str, case_name: str) -> str:
    """A scan's id: the head of the MD5 of the dataset's name and the case's. The paper's dataset uses these ids."""
    return hashlib.md5((dataset_name + case_name).encode()).hexdigest()[:10]


def to_ras(nifti: nib.Nifti1Image, dtype: type[np.number]) -> nib.Nifti1Image:
    """A volume cast to ``dtype`` and reoriented to the closest canonical RAS orientation: axes permuted and flipped,
    never resampled."""
    if nifti.get_data_dtype() != dtype:
        array = np.array(nifti.dataobj)
        if array.dtype != dtype:
            logger.debug(f"Converting {array.dtype} to {dtype}")
            array = array.astype(dtype)
        nifti = nib.Nifti1Image(array, nifti.affine, dtype=dtype)
    if orientations.aff2axcodes(nifti.affine) != ("R", "A", "S"):
        nifti = funcs.as_closest_canonical(nifti)
    return nifti


def write_source(out_dir: Path, name: str, version: str, scans_list: list[dict[str, Any]]) -> None:
    """The dataset-level files of the source format; the scans' folders are written by the converter."""
    labels = sorted({label for scan in scans_list for label in scan["labels"]})
    (out_dir / META_FILENAME).write_text(json.dumps({"name": name, "version": version, "labels": labels}, indent=1))
    (out_dir / SCANS_FILENAME).write_text(json.dumps(scans_list, indent=1))
