"""The segmentation prompts of a dataset directory (`seg/prompts.jsonl`) and their ground-truth masks."""

import gzip
from dataclasses import dataclass

import nibabel as nib
import numpy as np

from lesioncompass.benchmark.data import DataError, Manifest, check_splits

PROMPTS_PATH = "seg/prompts.jsonl"
WHOLE_ORGAN = "whole_organ"
MULTIPLE_LESIONS = "multiple_lesions"
SINGLE_LESION = "single_lesion"
CATEGORIES = (WHOLE_ORGAN, MULTIPLE_LESIONS, SINGLE_LESION)
CATEGORY_TO_WORDINGS = {
    WHOLE_ORGAN: ("Organ (name)", "Organ (adjective)", "Bilateral"),
    SINGLE_LESION: ("Region", "Region + Position (optional)", "Region + Position (required)", "Region + Size"),
    MULTIPLE_LESIONS: ("Region", "Region + Position", "Bilateral", "Multiple (stated)"),
}


@dataclass(frozen=True)
class Prompt:
    prompt_id: str
    dataset: str
    scan_id: str
    text: str
    category: str
    organ: str
    wording: str
    lesion_ids: tuple[int, ...]
    split: str
    short: bool

    @property
    def mask_path(self) -> str:
        return f"seg/masks/{self.scan_id}/{self.prompt_id}.nii.gz"

    @property
    def group_key(self) -> str:
        """The lesions the prompt designates, shared by its paraphrases."""
        return "|".join(str(i) for i in sorted(self.lesion_ids))


def _prompt(manifest: Manifest, record: dict) -> Prompt:
    prompt = Prompt(
        prompt_id=str(record["prompt_id"]),
        dataset=manifest.dataset,
        scan_id=str(record["scan_id"]),
        text=str(record["text"]),
        category=str(record["category"]),
        organ=str(record["organ"]),
        wording=str(record["wording"]),
        lesion_ids=tuple(int(i) for i in record["lesion_ids"]),
        split=str(record["split"]),
        short=bool(record["short"]),
    )
    where = f"{manifest.dataset}: prompt {prompt.prompt_id}"
    if prompt.category not in CATEGORIES:
        raise DataError(f"{where} has category {prompt.category!r}, not one of {CATEGORIES}")
    if prompt.wording not in CATEGORY_TO_WORDINGS[prompt.category]:
        raise DataError(f"{where}: wording {prompt.wording!r} is not one of {CATEGORY_TO_WORDINGS[prompt.category]}")
    if not prompt.lesion_ids or len(set(prompt.lesion_ids)) != len(prompt.lesion_ids):
        raise DataError(f"{where} must list distinct lesion ids, at least one")
    if (prompt.category == SINGLE_LESION) != (len(prompt.lesion_ids) == 1) and prompt.category != WHOLE_ORGAN:
        raise DataError(f"{where} is {prompt.category} with {len(prompt.lesion_ids)} lesions")
    return prompt


def load_prompts(manifest: Manifest) -> list[Prompt]:
    prompts_list = [_prompt(manifest, record) for record in manifest.read_jsonl(PROMPTS_PATH)]
    ids_list = [prompt.prompt_id for prompt in prompts_list]
    if len(set(ids_list)) != len(ids_list):
        raise DataError(f"{manifest.dataset}: {PROMPTS_PATH} repeats prompt ids")
    check_splits(manifest.dataset, PROMPTS_PATH, prompts_list)
    return prompts_list


def nifti_from_bytes(payload: bytes) -> nib.Nifti1Image:
    """A NIfTI image from the bytes of its file, gzipped (`.nii.gz`) or not (`.nii`)."""
    return nib.Nifti1Image.from_bytes(gzip.decompress(payload) if payload[:2] == b"\x1f\x8b" else payload)


def foreground(image: nib.Nifti1Image) -> np.ndarray:
    """A mask's voxels, any non-zero value being foreground, in C order: connected components are numbered in memory
    order, and a tie between two fragments is broken by that number."""
    return np.ascontiguousarray(np.asanyarray(image.dataobj) != 0)


def voxel_spacing(affine: np.ndarray) -> tuple[float, float, float]:
    """The size of a voxel along each array axis, in millimetres."""
    return tuple(float(s) for s in np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(axis=0)))
