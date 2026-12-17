"""Read a segmentation submission: a directory or a zip holding `<dataset>/<scan_id>/<prompt_id>.nii.gz` (or `.nii`,
in any case)."""

import os
import zipfile
from pathlib import Path, PurePosixPath

import nibabel as nib

from lesioncompass.benchmark.seg.prompts import nifti_from_bytes

MASK_SUFFIXES = (".nii.gz", ".nii")
IGNORED_PARTS = {"__MACOSX", ".DS_Store"}


class SubmissionError(ValueError):
    """The submission does not follow the expected layout or grid."""


def mask_suffix(name: str) -> str | None:
    """The suffix making ``name`` a mask, `.nii.gz` or `.nii` in any case, as written; None for another file."""
    return next((name[-len(suffix) :] for suffix in MASK_SUFFIXES if name.lower().endswith(suffix)), None)


class Submission:
    """The predicted masks of a submission, by (dataset, scan, prompt). A zip whose members all sit under one extra
    top-level folder is read as if they did not; in a directory, linked files and folders are followed. Files that
    are not masks are listed in ``ignored_list``."""

    def __init__(self, path: Path, dataset_names_list: list[str]) -> None:
        if not path.exists():
            raise SubmissionError(f"{path} does not exist")
        self.path = path
        self._archive: zipfile.ZipFile | None = None
        if path.is_dir():
            # os.walk: Path.rglob enters no linked folder before Python 3.13.
            names_list = [
                (Path(root) / name).relative_to(path).as_posix()
                for root, _, files_list in os.walk(path, followlinks=True)
                for name in files_list
            ]
        elif path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                names_list = [n for n in archive.namelist() if not n.endswith("/")]
        else:
            raise SubmissionError(f"{path} is neither a directory nor a .zip")
        names_list = [n for n in names_list if not IGNORED_PARTS & set(PurePosixPath(n).parts)]
        self.ignored_list = sorted(n for n in names_list if mask_suffix(n) is None)
        names_list = [n for n in names_list if mask_suffix(n) is not None]
        roots = {PurePosixPath(n).parts[0] for n in names_list if len(PurePosixPath(n).parts) == 4}
        self._prefix = ""
        if len(roots) == 1 and not roots & set(dataset_names_list):
            self._prefix = f"{roots.pop()}/"
        self.key_to_name: dict[tuple[str, str, str], str] = {}
        for name in names_list:
            parts = PurePosixPath(name.removeprefix(self._prefix)).parts
            if len(parts) != 3:
                raise SubmissionError(f"{name}: expected <dataset>/<scan_id>/<prompt_id>.nii.gz")
            key = (parts[0], parts[1], parts[2].removesuffix(mask_suffix(name)))
            if key in self.key_to_name:
                raise SubmissionError(f"{self.key_to_name[key]} and {name}: two masks for one prompt")
            self.key_to_name[key] = name

    def read(self, dataset: str, scan_id: str, prompt_id: str) -> nib.Nifti1Image | None:
        """The predicted mask of a prompt, None when the submission has none."""
        name = self.key_to_name.get((dataset, scan_id, prompt_id))
        if name is None:
            return None
        if self.path.is_dir():
            return nib.load(self.path / name)
        if self._archive is None:
            self._archive = zipfile.ZipFile(self.path)
        return nifti_from_bytes(self._archive.read(name))
