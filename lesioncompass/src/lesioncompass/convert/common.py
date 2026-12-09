"""What both converters share: the scan ids and the orientation."""

import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np

DATA_DIR = Path(__file__).parent / "data"


def scan_id(dataset_name: str, case_name: str) -> str:
    """A scan's id: the first 10 hex digits of the MD5 of the dataset name followed by the case name, as in the paper's
    dataset."""
    return hashlib.md5((dataset_name + case_name).encode()).hexdigest()[:10]


def to_ras(nifti: nib.Nifti1Image, dtype: type[np.number]) -> nib.Nifti1Image:
    """An image cast to ``dtype`` and reoriented to the closest canonical RAS orientation: axes permuted and flipped,
    never resampled."""
    if nifti.get_data_dtype() != dtype:
        nifti = nib.Nifti1Image(np.asanyarray(nifti.dataobj).astype(dtype), nifti.affine, dtype=dtype)
    return nib.as_closest_canonical(nifti)
