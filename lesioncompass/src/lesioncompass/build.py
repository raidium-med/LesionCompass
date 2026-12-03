"""The build: a source and its anatomy masks become a dataset in the release format (`benchmark/DATA_FORMAT.md`).

```
<out>/<dataset>/
  manifest.json
  images/<scan_id>.nii.gz
  seg/prompts.jsonl  seg/masks/<scan_id>/<prompt_id>.nii.gz
  lesions/lesions.jsonl  lesions/masks/<scan_id>.nii.gz
  vqa/questions.jsonl  vqa/answers.jsonl
```

Scans are named one by one (`prompts.name_scan`), in parallel, each writing its own masks; the categories, the
wordings and the short subsets are then decided over the dataset, and the questions drawn from the lesion records of
every scan with a prompt. The same source, anatomy and settings give the same files whatever the number of workers.
"""

import hashlib
import json
import logging
import multiprocessing
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from tqdm import tqdm

from lesioncompass.anatomy import anatomy_covers, read_region_to_index, sample_regions, split_classes
from lesioncompass.config import Config, load_config
from lesioncompass.prompts import name_scan
from lesioncompass.short import categories, paper_wording, short_prompts, short_questions
from lesioncompass.source import SPLITS, read_meta, read_scans, volume_path
from lesioncompass.vqa.generate import LETTERS, ScanQuestions, attach_visibility, generate_questions, load_settings
from lesioncompass.vqa.scene import Anatomy, build_scenes

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "manifest.json"
PLURAL = re.compile(r"\blesions\b")
# Families whose size is that of the largest lesion the answer rests on; the others hinge on the smallest.
LARGEST_SIZE_FAMILIES = frozenset({"presence", "region_choice", "organ_choice"})
# The lesion attributes written to lesions.jsonl, under their record's names.
LESION_FIELDS = (
    "outcome",
    "assigned_regions",
    "withheld",
    "longest_axis_mm",
    "volume_mm3",
    "n_voxels",
    "bbox_voxel",
    "bbox_size_mm",
    "centroid_voxel",
    "centroid_mm",
    "overlaps",
    "overlap_total",
    "n_fragments_attached",
    "geometry",
    "organ_distance_mm",
    "side_to_distance_mm",
)


@dataclass
class ScanResult:
    """What a worker hands back of one scan: its prompts without their masks, and its lesion records."""

    scan_id: str
    split: str
    prompts_list: list[dict[str, Any]]
    records_list: list[dict[str, Any]]
    skipped: bool = False


def _fortran(array: np.ndarray, dtype: type[np.number]) -> np.ndarray:
    """The array in the order NIfTI stores voxels: written four times faster, the same file."""
    return np.asfortranarray(array, dtype=dtype)


def _prompt_id(scan_id: str, index: int) -> str:
    return f"{scan_id}-{index:03d}"


def _build_scan(
    scan: dict[str, Any],
    source_dir: Path,
    anatomy_dir: Path,
    dataset_dir: Path,
    config: Config,
    region_to_index: dict[str, int],
    link_images: bool = False,
) -> ScanResult:
    """Name one scan and write its masks and its image; a scan whose anatomy mask lacks a region is skipped."""
    scan_id, split = scan["scan_id"], scan["split"]
    classes = split_classes(config, source_dir, scan)
    if not classes:
        return ScanResult(scan_id, split, [], [])
    if not anatomy_covers(anatomy_dir, scan_id, sample_regions(config, classes)):
        return ScanResult(scan_id, split, [], [], skipped=True)
    ts_array = np.asanyarray(nib.load(anatomy_dir / f"{scan_id}.nii.gz").dataobj)
    result = name_scan(scan, source_dir, ts_array, config, region_to_index)
    if not result.prompts_list:
        return ScanResult(scan_id, split, [], result.records_list)
    masks_dir = dataset_dir / "seg" / "masks" / scan_id
    masks_dir.mkdir(parents=True, exist_ok=True)
    prompts_list = []
    for index, prompt in enumerate(result.prompts_list):
        mask = nib.Nifti1Image(_fortran(prompt["mask"], np.uint8), result.affine)
        nib.save(mask, masks_dir / f"{_prompt_id(scan_id, index)}.nii.gz")
        prompts_list.append(
            {"index": index, "text": prompt["text"], "info": prompt["info"], "ids": prompt["lesion_ids"]}
        )
    dtype = np.uint8 if int(result.lesion_labels.max()) < 256 else np.uint16
    lesions = nib.Nifti1Image(_fortran(result.lesion_labels, dtype), result.affine)
    nib.save(lesions, dataset_dir / "lesions" / "masks" / f"{scan_id}.nii.gz")
    image_path = dataset_dir / "images" / f"{scan_id}.nii.gz"
    if link_images:
        image_path.symlink_to(volume_path(source_dir, scan_id).resolve())
    else:
        shutil.copyfile(volume_path(source_dir, scan_id), image_path)
    return ScanResult(scan_id, split, prompts_list, result.records_list)


def _prompt_rows(results_list: list[ScanResult]) -> list[dict[str, Any]]:
    """Every prompt of the dataset, with its category, its wording as the paper names it, and its short flag."""
    rows_list = []
    for result in results_list:
        scan_rows = [
            {
                "scan_id": result.scan_id,
                "split": result.split,
                "index": prompt["index"],
                "text": prompt["text"],
                "info": prompt["info"],
                "lesion_ids": prompt["ids"],
            }
            for prompt in result.prompts_list
        ]
        for row, category in zip(scan_rows, categories(scan_rows)):
            row["category"] = category
        rows_list += scan_rows
    short = short_prompts(rows_list)
    return [
        {
            "prompt_id": _prompt_id(row["scan_id"], row["index"]),
            "scan_id": row["scan_id"],
            "text": row["text"],
            "category": row["category"],
            "organ": row["info"]["organ"],
            "wording": paper_wording(row["category"], row["info"]),
            "lesion_ids": row["lesion_ids"],
            "split": row["split"],
            "short": (row["scan_id"], row["index"]) in short,
        }
        for row in rows_list
    ]


def _lesion_rows(results_list: list[ScanResult], anatomy: Anatomy) -> list[dict[str, Any]]:
    """Every lesion of the dataset's scans, with its attributes and the relative words its geometry earns."""
    rows_list = []
    for result in results_list:
        for record in sorted(result.records_list, key=lambda record: record["instance_id"]):
            organ = anatomy.organ_of(record)
            row = {
                "lesion_id": record["instance_id"],
                "scan_id": result.scan_id,
                "split": result.split,
                "source_label": record["source_label"],
                "organ": organ,
                **{name: record[name] for name in LESION_FIELDS if name in record},
            }
            geometry, regions = record.get("geometry"), tuple(record.get("assigned_regions") or ())
            if geometry and regions:
                row["relative_words"] = anatomy.profile(organ).relative_words(geometry, regions)
            rows_list.append(row)
    return rows_list


def _prior_key(qa: dict[str, Any]) -> tuple[str, str, str, bool]:
    """A question's type: its format, its family, its organ (but for an organ choice, whose answer is the organ), and
    for an open question whether it asks of several lesions."""
    organ = qa["organ"] if qa["family"] != "organ_choice" else ""
    return qa["format"], qa["family"], organ, qa["format"] == "open" and bool(PLURAL.search(qa["question"]))


def _answer_text(qa: dict[str, Any]) -> str:
    return qa["options"][qa["answer_index"]] if qa["format"] == "mcq" else str(qa["answer"])


def _prior_answers(scan_to_questions: dict[str, ScanQuestions]) -> dict[str, str | None]:
    """Per question, the per-question-type prior: the training split's most frequent answer to its type, per tier.

    A multiple choice takes the option whose text was most often right, the first on a tie (so `A` for a type no
    training question has); another format the most frequent answer, the first in alphabetical order on a tie, or
    None for a type no training question has.
    """
    tier_to_counts: dict[str, dict[tuple, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for questions in scan_to_questions.values():
        if questions.split == "train":
            for qa in questions.qa_list:
                tier_to_counts[qa["tier"]][_prior_key(qa)][_answer_text(qa)] += 1
    id_to_prior: dict[str, str | None] = {}
    for questions in scan_to_questions.values():
        for qa in questions.qa_list:
            seen = tier_to_counts[qa["tier"]].get(_prior_key(qa), Counter())
            if qa["format"] == "mcq":
                best = max(range(len(qa["options"])), key=lambda i, qa=qa, seen=seen: (seen[qa["options"][i]], -i))
                id_to_prior[qa["id"]] = LETTERS[best]
            else:
                id_to_prior[qa["id"]] = max(sorted(seen), key=seen.get) if seen else None
    return id_to_prior


def _size_mm(qa: dict[str, Any], geometry: dict[str, Any]) -> float | None:
    """The longest box side of the lesion the answer hinges on: the largest it rests on for the families asking for
    any lesion, else the smallest."""
    instance_to_box, spacing = geometry.get("instances", {}), geometry.get("spacing")
    boxes = [instance_to_box[str(i)] for i in qa["support"]["instances"] if str(i) in instance_to_box]
    if not boxes or not spacing:
        return None
    sizes = [max((last - first + 1) * step for (first, last), step in zip(box, spacing)) for box in boxes]
    return float(max(sizes) if qa["family"] in LARGEST_SIZE_FAMILIES else min(sizes))


def _question_rows(
    scan_to_questions: dict[str, ScanQuestions],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    split_to_scans: dict[str, list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
    for scan_id, questions in scan_to_questions.items():
        split_to_scans[questions.split].append((scan_id, questions.qa_list))
    short = short_questions(split_to_scans)
    id_to_prior = _prior_answers(scan_to_questions)
    questions_list, answers_list = [], []
    for scan_id, questions in scan_to_questions.items():
        for qa in questions.qa_list:
            questions_list.append(
                {
                    "id": qa["id"],
                    "scan_id": scan_id,
                    "tier": qa["tier"],
                    "format": qa["format"],
                    "question": qa["question"],
                    "options": qa["options"] if qa["format"] == "mcq" else [],
                    "split": questions.split,
                    "short": qa["id"] in short,
                }
            )
            answers_list.append(
                {
                    "id": qa["id"],
                    "answer": str(qa["answer"]),
                    "family": qa["family"],
                    "organ": qa["organ"],
                    "size_mm": _size_mm(qa, questions.geometry),
                    "prior_answer": id_to_prior[qa["id"]],
                }
            )
    return questions_list, answers_list


def _write_jsonl(path: Path, rows_list: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows_list))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(
    dataset_dir: Path,
    name: str,
    version: str,
    prompts_list: list[dict[str, Any]],
    questions_list: list[dict[str, Any]],
) -> None:
    counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        prompts = [row for row in prompts_list if row["split"] == split]
        questions = [row for row in questions_list if row["split"] == split]
        if prompts:
            counts[split] = {
                "scans": len({row["scan_id"] for row in prompts}),
                "prompts": len(prompts),
                "prompts_short": sum(row["short"] for row in prompts),
                "questions": len(questions),
                "questions_short": sum(row["short"] for row in questions),
            }
    paths_list = sorted(p for p in dataset_dir.rglob("*") if p.is_file() and p.name != MANIFEST_FILENAME)
    files = {path.relative_to(dataset_dir).as_posix(): _sha256(path) for path in tqdm(paths_list, desc="sha256")}
    manifest = {"dataset": name, "version": version, "counts": counts, "files": files}
    (dataset_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=1) + "\n")


def build(
    source_dir: Path, anatomy_dir: Path, out_dir: Path, version: str, workers: int = 1, link_images: bool = False
) -> Path:
    """Write ``<out_dir>/<dataset>/`` from a source and its anatomy masks; returns the dataset directory.

    ``link_images`` links each image to the source's CT instead of copying it.
    """
    meta = read_meta(source_dir)
    name = meta["name"]
    config = load_config(name)
    settings = load_settings()
    if name not in settings.raw["scope"]:
        raise ValueError(f"{name} has no entry in vqa.yaml's scope: say which organs it annotates in full")
    region_to_index = read_region_to_index(anatomy_dir)
    dataset_dir = out_dir / name
    if dataset_dir.exists() and any(dataset_dir.iterdir()):
        raise FileExistsError(f"{dataset_dir} is not empty: build into a new directory")
    for sub in ("images", "seg/masks", "lesions/masks", "vqa"):
        (dataset_dir / sub).mkdir(parents=True, exist_ok=True)

    scans_list = read_scans(source_dir)
    worker = partial(
        _build_scan,
        source_dir=source_dir,
        anatomy_dir=anatomy_dir,
        dataset_dir=dataset_dir,
        config=config,
        region_to_index=region_to_index,
        link_images=link_images,
    )
    if workers > 1:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context) as executor:
            results_list = list(tqdm(executor.map(worker, scans_list, chunksize=1), total=len(scans_list)))
    else:
        results_list = [worker(scan) for scan in tqdm(scans_list)]
    skipped_list = [result.scan_id for result in results_list if result.skipped]
    if skipped_list:
        logger.warning(f"{len(skipped_list)} scans skipped: their anatomy mask lacks a region (e.g. {skipped_list[0]})")
    kept_list = [result for result in results_list if result.prompts_list]

    prompts_list = _prompt_rows(kept_list)
    _write_jsonl(dataset_dir / "seg" / "prompts.jsonl", prompts_list)
    anatomy = Anatomy.from_config(config)
    _write_jsonl(dataset_dir / "lesions" / "lesions.jsonl", _lesion_rows(kept_list, anatomy))

    scenes = build_scenes({result.scan_id: (result.split, result.records_list) for result in kept_list}, anatomy)
    allowed = set(settings.raw.get("source_structures", {}).get(name, []))
    scan_to_source_labels = {
        scan["scan_id"]: frozenset(allowed.intersection(scan.get("labels") or [])) for scan in scans_list
    }
    attach_visibility(scenes, anatomy_dir, source_dir, scan_to_source_labels, region_to_index, settings, workers)
    scan_to_questions = generate_questions(scenes, anatomy, settings, settings.raw["scope"][name])
    questions_list, answers_list = _question_rows(scan_to_questions)
    _write_jsonl(dataset_dir / "vqa" / "questions.jsonl", questions_list)
    _write_jsonl(dataset_dir / "vqa" / "answers.jsonl", answers_list)

    _write_manifest(dataset_dir, name, version, prompts_list, questions_list)
    logger.info(
        f"{name}: {len(kept_list)} scans, {len(prompts_list)} prompts, {len(questions_list)} questions in {dataset_dir}"
    )
    return dataset_dir
