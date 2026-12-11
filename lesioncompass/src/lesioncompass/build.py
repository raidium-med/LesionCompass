"""The build: a source and its anatomy masks become a dataset in the release format (`benchmark/DATA_FORMAT.md`).

Three steps. The lesion step, done once per directory, names each scan (`prompts.name_scan`), in parallel, writes
each scan's image and lesion mask, then the lesion attributes, and keeps what it found in
`<out>/.lesioncompass/<dataset>/` for the other two. The prompt step writes the prompt masks, then decides the
categories, the wordings and the short subset over the dataset; the question step draws the questions from the lesion
records of every scan with a prompt. A step whose files are written is skipped; each holds the directory's lock, so
that commands running at once take turns. The files depend neither on the number of workers nor on the steps running
together or apart.
"""

import fcntl
import hashlib
import importlib.metadata
import json
import logging
import pickle
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from tqdm import tqdm

from lesioncompass.anatomy import anatomy_covers, read_region_to_index, recorded_regions, scan_regions, split_classes
from lesioncompass.config import Config, load_config, load_raw_config
from lesioncompass.parallel import parallel_map
from lesioncompass.prompts import name_scan
from lesioncompass.short import categories, paper_wording, short_prompts, short_questions
from lesioncompass.source import SPLITS, dataset_name, read_scans, scan_labels, volume_path
from lesioncompass.vqa.generate import LETTERS, ScanQuestions, attach_visibility, generate_questions, load_settings
from lesioncompass.vqa.scene import Anatomy, build_scenes

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "manifest.json"
STATE_DIRNAME = ".lesioncompass"
STEPS = ("prompts", "vqa")
PLURAL = re.compile(r"\blesions\b")
# Families whose size is that of the largest lesion the answer rests on; the others hinge on the smallest.
LARGEST_SIZE_FAMILIES = frozenset({"presence", "region_choice", "organ_choice"})
# The lesion attributes written to attributes.jsonl, under their record's names.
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
    """What the lesion step keeps of one scan: its prompts without their masks, its lesion records, its affine.

    A prompt's mask is its lesions in the scan's lesion mask, plus ``overwritten``: the flat indices (C order) of its
    voxels that a lesion of a later class took there.
    """

    scan_id: str
    split: str
    prompts_list: list[dict[str, Any]]
    records_list: list[dict[str, Any]]
    affine: np.ndarray | None = None
    skipped: bool = False


@dataclass
class Lesions:
    """The lesion step's results, kept for the other steps: the scans with a prompt, and what they were built from."""

    fingerprint: str
    kept_list: list[ScanResult]


def _fortran(array: np.ndarray, dtype: type[np.number]) -> np.ndarray:
    """The array in the order NIfTI stores voxels: written four times faster, the same file."""
    return np.asfortranarray(array, dtype=dtype)


def _prompt_id(scan_id: str, index: int) -> str:
    return f"{scan_id}-{index:03d}"


def _name_scan(
    scan: dict[str, Any],
    source_dir: Path,
    anatomy_dir: Path,
    dataset_dir: Path,
    config: Config,
    region_to_index: dict[str, int],
    link_images: bool = False,
) -> ScanResult:
    """Name one scan and write its lesion mask and its image; a scan with no anatomy mask covering its regions is
    skipped."""
    scan_id, split = scan["scan_id"], scan["split"]
    classes_list = split_classes(config, source_dir, scan)
    if not classes_list:
        return ScanResult(scan_id, split, [], [])
    if not anatomy_covers(anatomy_dir, scan_id, scan_regions(config, classes_list)):
        return ScanResult(scan_id, split, [], [], skipped=True)
    ts_array = np.asanyarray(nib.load(anatomy_dir / f"{scan_id}.nii.gz").dataobj)
    result = name_scan(scan, source_dir, ts_array, config, region_to_index)
    if not result.prompts_list:
        return ScanResult(scan_id, split, [], result.records_list)
    prompts_list = [
        {
            "index": index,
            "text": prompt["text"],
            "info": prompt["info"],
            "lesion_ids": prompt["lesion_ids"],
            "overwritten": np.flatnonzero(prompt["mask"] & ~np.isin(result.lesion_labels, prompt["lesion_ids"])),
        }
        for index, prompt in enumerate(result.prompts_list)
    ]
    dtype = np.uint8 if int(result.lesion_labels.max()) < 256 else np.uint16
    lesions = nib.Nifti1Image(_fortran(result.lesion_labels, dtype), result.affine)
    nib.save(lesions, dataset_dir / "lesions" / "masks" / f"{scan_id}.nii.gz")
    image_path = dataset_dir / "images" / f"{scan_id}.nii.gz"
    if link_images:
        image_path.symlink_to(volume_path(source_dir, scan_id).resolve())
    else:
        _write_image(volume_path(source_dir, scan_id), image_path)
    return ScanResult(scan_id, split, prompts_list, result.records_list, result.affine)


def _write_image(ct_path: Path, image_path: Path) -> None:
    """The CT without its header's extensions and free text, where a converter may have left the patient's age, sex
    or exam dates; its voxels and affine as they are."""
    ct = nib.load(ct_path)
    ct.header.extensions.clear()
    ct.header["descrip"] = b""
    ct.header["aux_file"] = b""
    nib.save(ct, image_path)


def _write_prompt_masks(result: ScanResult, dataset_dir: Path) -> None:
    """Write a scan's prompt masks, from its lesion mask."""
    lesion_labels = np.asanyarray(nib.load(dataset_dir / "lesions" / "masks" / f"{result.scan_id}.nii.gz").dataobj)
    masks_dir = dataset_dir / "seg" / "masks" / result.scan_id
    masks_dir.mkdir(parents=True, exist_ok=True)
    for prompt in result.prompts_list:
        mask = np.isin(lesion_labels, prompt["lesion_ids"])
        mask[np.unravel_index(prompt["overwritten"], mask.shape)] = True
        path = masks_dir / f"{_prompt_id(result.scan_id, prompt['index'])}.nii.gz"
        nib.save(nib.Nifti1Image(_fortran(mask, np.uint8), result.affine), path)


def _prompt_rows(results_list: list[ScanResult]) -> list[dict[str, Any]]:
    """Every prompt of the dataset, with its category, its wording as the paper names it, and its short flag."""
    rows_list: list[dict[str, Any]] = []
    for result in results_list:
        rows_list += [
            {"scan_id": result.scan_id, "split": result.split, "category": category, **prompt}
            for prompt, category in zip(result.prompts_list, categories(result.prompts_list))
        ]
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


def _prior_key(qa: dict[str, Any]) -> tuple[str, str, str, str, bool]:
    """A question's type: its tier, its format, its family, its organ (but for an organ choice, whose answer is the
    organ), and for an open question whether it asks of several lesions."""
    organ = qa["organ"] if qa["family"] != "organ_choice" else ""
    plural = qa["format"] == "open" and bool(PLURAL.search(qa["question"]))
    return qa["tier"], qa["format"], qa["family"], organ, plural


def _answer_text(qa: dict[str, Any]) -> str:
    return qa["options"][qa["answer_index"]] if qa["format"] == "mcq" else str(qa["answer"])


def _prior_answers(scan_to_questions: dict[str, ScanQuestions]) -> dict[str, str | None]:
    """Per question, the per-question-type prior: the training split's most frequent answer to its type.

    A multiple choice takes the option whose text was most often right, the first on a tie (so `A` for a type no
    training question has); another format the most frequent answer, the first in alphabetical order on a tie, or
    None for a type no training question has.
    """
    type_to_answer_counts: dict[tuple[str, str, str, str, bool], Counter] = defaultdict(Counter)
    for questions in scan_to_questions.values():
        if questions.split == "train":
            for qa in questions.qa_list:
                type_to_answer_counts[_prior_key(qa)][_answer_text(qa)] += 1
    id_to_prior: dict[str, str | None] = {}
    for questions in scan_to_questions.values():
        for qa in questions.qa_list:
            answer_to_count = type_to_answer_counts.get(_prior_key(qa), Counter())
            if qa["format"] == "mcq":
                counts_list = [answer_to_count[option] for option in qa["options"]]
                id_to_prior[qa["id"]] = LETTERS[counts_list.index(max(counts_list))]
            else:
                id_to_prior[qa["id"]] = max(sorted(answer_to_count), key=answer_to_count.get, default=None)
    return id_to_prior


def _size_mm(qa: dict[str, Any], geometry: dict[str, Any]) -> float | None:
    """The longest box side of the lesion the answer hinges on: the largest it rests on for the families asking for
    any lesion, else the smallest."""
    instance_to_box, spacing = geometry.get("instances", {}), geometry.get("spacing")
    boxes_list = [instance_to_box[str(i)] for i in qa["support"]["instances"] if str(i) in instance_to_box]
    if not boxes_list or not spacing:
        return None
    sizes_list = [max((last - first + 1) * step for (first, last), step in zip(box, spacing)) for box in boxes_list]
    return float(max(sizes_list) if qa["family"] in LARGEST_SIZE_FAMILIES else min(sizes_list))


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


def _write_text(path: Path, text: str) -> None:
    """Write through a temporary file, so that a file that exists is whole: a later command takes it as written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(text)
    tmp_path.replace(path)


def _write_jsonl(path: Path, rows_list: list[dict[str, Any]]) -> None:
    _write_text(path, "".join(json.dumps(row) + "\n" for row in rows_list))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _write_manifest(
    dataset_dir: Path, name: str, version: str, kept_list: list[ScanResult]
) -> dict[str, dict[str, int]]:
    """Write the counts per split of what the directory holds, and the SHA-256 of every file; returns the counts."""
    split_to_counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        n_scans = sum(result.split == split for result in kept_list)
        if n_scans:
            split_to_counts[split] = {"scans": n_scans}
    for task, folder in (("prompts", "seg"), ("questions", "vqa")):
        path = dataset_dir / folder / f"{task}.jsonl"
        if path.exists():
            rows_list = _read_jsonl(path)
            for split, name_to_count in split_to_counts.items():
                shorts_list = [row["short"] for row in rows_list if row["split"] == split]
                name_to_count |= {task: len(shorts_list), f"{task}_short": sum(shorts_list)}
    paths_list = sorted(p for p in dataset_dir.rglob("*") if p.is_file() and p.name != MANIFEST_FILENAME)
    path_to_sha256 = {p.relative_to(dataset_dir).as_posix(): _sha256(p) for p in tqdm(paths_list, desc="sha256")}
    manifest = {"dataset": name, "version": version, "counts": split_to_counts, "files": path_to_sha256}
    _write_text(dataset_dir / MANIFEST_FILENAME, json.dumps(manifest, indent=1) + "\n")
    return split_to_counts


class Build:
    """The build of one dataset into ``<out_dir>/<dataset>/``, from a source and its anatomy masks."""

    def __init__(
        self, source_dir: Path, anatomy_dir: Path, out_dir: Path, version: str, workers: int, link_images: bool
    ) -> None:
        self.source_dir, self.anatomy_dir = source_dir, anatomy_dir
        self.version, self.workers, self.link_images = version, workers, link_images
        self.name = dataset_name(source_dir)
        self.config = load_config(self.name)
        self.region_to_index = read_region_to_index(anatomy_dir)
        self.dataset_dir = out_dir / self.name
        self.state_dir = out_dir / STATE_DIRNAME / self.name

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Hold the directory, so that commands running at once in it take turns, one step at a time."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with (self.state_dir / "lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _fingerprint(self) -> str:
        """What the lesion step depends on: the source and the anatomy (their paths, each scan's labels and segmented
        regions, the region indices; not the voxels, too long to read), the settings, the package version,
        `--version` and how the images are written."""
        scans_list = [
            [
                scan["scan_id"],
                scan["split"],
                scan_labels(self.source_dir, scan["scan_id"]),
                recorded_regions(self.anatomy_dir, scan["scan_id"]),
            ]
            for scan in read_scans(self.source_dir)
        ]
        name_to_input = {
            "lesioncompass": importlib.metadata.version("lesioncompass"),
            "source": [str(self.source_dir.resolve()), scans_list],
            "anatomy": [str(self.anatomy_dir.resolve()), self.region_to_index],
            "config": load_raw_config(self.name),
            "version": self.version,
            "link_images": self.link_images,
        }
        return hashlib.sha256(json.dumps(name_to_input, sort_keys=True).encode()).hexdigest()

    def lesions(self) -> Lesions:
        """The lesion step's results: read back if a command already wrote them here, computed and kept otherwise."""
        state_path = self.state_dir / "lesions.pkl"
        fingerprint = self._fingerprint()
        with self._locked():
            if state_path.exists() and (self.dataset_dir / "lesions" / "attributes.jsonl").exists():
                with state_path.open("rb") as file:
                    lesions = pickle.load(file)
                if lesions.fingerprint != fingerprint:
                    raise FileExistsError(
                        f"{self.dataset_dir} was built from other inputs (source, anatomy, settings, package version, "
                        "--version or --link-images): delete it or build into a new directory"
                    )
                logger.info(f"{self.name}: lesions read back from {state_path}")
                return lesions
            if self.dataset_dir.exists() and any(self.dataset_dir.iterdir()):
                raise FileExistsError(
                    f"{self.dataset_dir} is not empty but holds no finished lesion step: delete it or build into a new "
                    "directory"
                )
            lesions = Lesions(fingerprint, self._name_scans())
            with state_path.with_suffix(".tmp").open("wb") as file:
                pickle.dump(lesions, file)
            state_path.with_suffix(".tmp").replace(state_path)
        return lesions

    def _name_scans(self) -> list[ScanResult]:
        for sub in ("images", "lesions/masks"):
            (self.dataset_dir / sub).mkdir(parents=True, exist_ok=True)
        scans_list = read_scans(self.source_dir)
        worker = partial(
            _name_scan,
            source_dir=self.source_dir,
            anatomy_dir=self.anatomy_dir,
            dataset_dir=self.dataset_dir,
            config=self.config,
            region_to_index=self.region_to_index,
            link_images=self.link_images,
        )
        results_list = parallel_map(worker, scans_list, workers=self.workers, desc="lesions")
        skipped_list = [result.scan_id for result in results_list if result.skipped]
        if skipped_list:
            logger.warning(
                f"{len(skipped_list)} scans skipped: they have no anatomy mask covering their regions "
                f"(e.g. {skipped_list[0]})"
            )
        kept_list = [result for result in results_list if result.prompts_list]
        anatomy = Anatomy.from_config(self.config)
        _write_jsonl(self.dataset_dir / "lesions" / "attributes.jsonl", _lesion_rows(kept_list, anatomy))
        return kept_list

    def prompts(self, lesions: Lesions) -> None:
        """Write `seg/`: the prompt masks, then every prompt with its category, wording and short flag."""
        prompts_path = self.dataset_dir / "seg" / "prompts.jsonl"
        with self._locked():
            if prompts_path.exists():
                logger.info(f"{self.name}: {prompts_path} already written")
                return
            worker = partial(_write_prompt_masks, dataset_dir=self.dataset_dir)
            parallel_map(worker, lesions.kept_list, workers=self.workers, desc="prompts")
            _write_jsonl(prompts_path, _prompt_rows(lesions.kept_list))

    def questions(self, lesions: Lesions) -> None:
        """Write `vqa/`: the questions drawn from the lesion records, and their answers."""
        answers_path = self.dataset_dir / "vqa" / "answers.jsonl"
        with self._locked():
            if answers_path.exists():
                logger.info(f"{self.name}: {answers_path} already written")
                return
            settings = load_settings()
            anatomy = Anatomy.from_config(self.config)
            scan_to_scene = build_scenes(
                {result.scan_id: (result.split, result.records_list) for result in lesions.kept_list}, anatomy
            )
            allowed = set(settings.raw.get("source_structures", {}).get(self.name, []))
            scan_to_source_labels = {
                scan["scan_id"]: frozenset(allowed.intersection(scan_labels(self.source_dir, scan["scan_id"])))
                for scan in read_scans(self.source_dir)
            }
            attach_visibility(
                scan_to_scene,
                self.anatomy_dir,
                self.source_dir,
                scan_to_source_labels,
                self.region_to_index,
                settings,
                self.workers,
            )
            scan_to_questions = generate_questions(scan_to_scene, anatomy, settings, settings.raw["scope"][self.name])
            questions_list, answers_list = _question_rows(scan_to_questions)
            _write_jsonl(self.dataset_dir / "vqa" / "questions.jsonl", questions_list)
            _write_jsonl(answers_path, answers_list)

    def manifest(self, lesions: Lesions) -> dict[str, dict[str, int]]:
        with self._locked():
            return _write_manifest(self.dataset_dir, self.name, self.version, lesions.kept_list)


def build(
    source_dir: Path,
    anatomy_dir: Path,
    out_dir: Path,
    version: str = "1.0.0",
    workers: int = 1,
    link_images: bool = False,
    steps: tuple[str, ...] = STEPS,
) -> Path:
    """Write ``<out_dir>/<dataset>/`` from a source and its anatomy masks: the lesions, then ``steps`` ("prompts",
    "vqa"), then the manifest; returns the dataset directory.

    ``link_images`` links each image to the source's CT, its header as it is, instead of writing it.
    """
    run = Build(source_dir, anatomy_dir, out_dir, version, workers, link_images)
    if "vqa" in steps and run.name not in load_settings().raw["scope"]:
        raise ValueError(f"{run.name} has no entry in vqa.yaml's scope: say which organs it annotates in full")
    lesions = run.lesions()
    if "prompts" in steps:
        run.prompts(lesions)
    if "vqa" in steps:
        run.questions(lesions)
    counts = run.manifest(lesions)
    logger.info(f"{run.name}: {counts} in {run.dataset_dir}")
    return run.dataset_dir
