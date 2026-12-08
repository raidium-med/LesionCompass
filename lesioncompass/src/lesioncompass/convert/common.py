"""What both converters share: the scan ids and the orientation."""

import hashlib
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel import funcs, orientations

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
