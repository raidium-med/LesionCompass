"""Score a segmentation submission and write the per-item tables, the scores and `metrics.md`."""

import json
import logging
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lesioncompass.benchmark import __version__
from lesioncompass.benchmark.data import DataError, Manifest, select
from lesioncompass.benchmark.seg.grounding import (
    SCAN_LESIONS_CATEGORY,
    SUMMARY_ROWS,
    grounded_units,
    grounding_scores,
    summary,
)
from lesioncompass.benchmark.seg.metrics import Box, bounding_box, gt_instances, paste, prompt_metrics, union_box
from lesioncompass.benchmark.seg.prompts import (
    MULTIPLE_LESIONS,
    SINGLE_LESION,
    WHOLE_ORGAN,
    Prompt,
    foreground,
    load_prompts,
    nifti_from_bytes,
    voxel_spacing,
)
from lesioncompass.benchmark.seg.scores import ALL, GLOBAL_ORGAN, SCORE_KEY_COLUMNS, model_scores
from lesioncompass.benchmark.seg.sizes import size_scores, size_units
from lesioncompass.benchmark.seg.submission import Submission, SubmissionError

logger = logging.getLogger(__name__)

POOLED = "pooled"
AFFINE_TOLERANCE = 1e-3
SCORE_KEYS = tuple(SCORE_KEY_COLUMNS)
TAXONOMY_COLUMNS = ("dataset", "scan_id", "prompt_id", "organ", "category", "wording", "group_key")
CATEGORY_NAMES = {WHOLE_ORGAN: "Whole organ", SINGLE_LESION: "Single lesion", MULTIPLE_LESIONS: "Multiple lesions"}


@dataclass(frozen=True)
class Crop:
    """A mask cropped to the box of its voxels; ``box`` None for an empty mask."""

    box: Box | None
    array: np.ndarray | None


EMPTY = Crop(None, None)


@dataclass
class Tables:
    prompts: pd.DataFrame
    lesions: pd.DataFrame
    components: pd.DataFrame
    scope_to_tables: dict[str, "ScopeTables"]


def _check_grid(where: str, image, shape: tuple[int, ...], affine: np.ndarray) -> None:
    if tuple(image.shape) != shape:
        raise SubmissionError(f"{where}: shape {tuple(image.shape)}, the image's is {shape}")
    if not np.allclose(image.affine, affine, atol=AFFINE_TOLERANCE):
        raise SubmissionError(f"{where}: its affine differs from the image's; masks must be on the image's grid")


def _cropped(mask: np.ndarray) -> Crop:
    """The mask cut to the box of its voxels, copied so that the whole volume is freed."""
    box = bounding_box(mask)
    return Crop(box, None if box is None else mask[box].copy())


def _on_box(crop: Crop, box: Box) -> np.ndarray:
    """A cropped mask on the grid of ``box``, in C order."""
    if crop.box is None:
        return np.zeros(tuple(s.stop - s.start for s in box), dtype=bool)
    return paste(crop.array, crop.box, box)


def _scored(gt: Crop, pred: Crop, spacing: tuple[float, float, float], n_declared: int, scan_lesions=None):
    """The metrics of a prediction against a ground truth, on the box holding both. ``scan_lesions``: the scan's
    lesion labelling, as a `Crop`."""
    box = union_box(gt.box, pred.box)
    labels = None if scan_lesions is None else paste(scan_lesions.array, scan_lesions.box, box)
    return prompt_metrics(_on_box(gt, box), _on_box(pred, box), spacing, n_declared, labels)


def score_scan(manifest: Manifest, prompts_list: list[Prompt], submission: Submission) -> dict[str, list[dict]]:
    """The rows of one scan's prompts. Every mask is cropped to the box of its voxels, and each prompt is scored on the
    box holding its ground truth and its prediction: the metrics only see non-zero voxels, so a crop changes none.

    A grounded prompt is also scored with the prediction of each whole-organ prompt of its organ, the mean of those
    scores being its whole-organ reference (the grounding benefit's second term); without a whole-organ prompt in the
    scan, its reference is its own score."""
    gt_list: list[Crop] = []
    shape, affine = None, None
    for prompt in prompts_list:
        image = nifti_from_bytes(manifest.read_bytes(prompt.mask_path))
        if shape is None:
            shape, affine = tuple(image.shape), image.affine
        else:
            _check_grid(f"{manifest.dataset}: {prompt.mask_path}", image, shape, affine)
        gt_list.append(_cropped(foreground(image)))
        if gt_list[-1].box is None:
            raise DataError(f"{manifest.dataset}: {prompt.mask_path} is empty")
    spacing = voxel_spacing(affine)

    pred_list: list[Crop | None] = []
    for prompt in prompts_list:
        image = submission.read(prompt.dataset, prompt.scan_id, prompt.prompt_id)
        if image is not None:
            _check_grid(f"{prompt.dataset}/{prompt.scan_id}/{prompt.prompt_id}", image, shape, affine)
        pred_list.append(None if image is None else _cropped(foreground(image)))

    union_of_boxes = gt_list[0].box
    for gt in gt_list[1:]:
        union_of_boxes = union_box(union_of_boxes, gt.box)
    union = np.zeros(tuple(s.stop - s.start for s in union_of_boxes), dtype=bool)
    for gt in gt_list:
        union |= paste(gt.array, gt.box, union_of_boxes)
    n_lesions = len({i for prompt in prompts_list for i in prompt.lesion_ids})
    scan_lesions = Crop(union_of_boxes, gt_instances(union, spacing, n_lesions))
    organ_to_whole_organ_preds: dict[str, list[Crop]] = defaultdict(list)
    for prompt, pred in zip(prompts_list, pred_list):
        if prompt.category == WHOLE_ORGAN:
            organ_to_whole_organ_preds[prompt.organ].append(pred or EMPTY)

    rows: dict[str, list[dict]] = defaultdict(list)
    for prompt, gt, pred in zip(prompts_list, gt_list, pred_list):
        n_declared = len(prompt.lesion_ids)
        metrics = _scored(gt, pred or EMPTY, spacing, n_declared, scan_lesions)
        references_list = []
        if prompt.category != WHOLE_ORGAN:
            references_list = [_scored(gt, w, spacing, n_declared) for w in organ_to_whole_organ_preds[prompt.organ]]
        taxonomy = {column: getattr(prompt, column) for column in TAXONOMY_COLUMNS}
        rows["prompts"].append(
            {
                **taxonomy,
                "text": prompt.text,
                "n_lesions": n_declared,
                "missing": pred is None,
                "dice": metrics.dice,
                "tp": metrics.tp,
                "fp": metrics.fp,
                "fn": metrics.fn,
                "n_pred": metrics.n_pred,
                "n_gt_derived": metrics.n_gt,
                "lesion_dice_mean": metrics.lesion_dice_mean,
                "n_touched": metrics.n_touched,
                "n_whole_organ_prompts": len(references_list),
                "dice_whole_organ_pred": np.mean([m.dice for m in references_list or [metrics]]),
                "f1_whole_organ_pred": np.mean([m.f1 for m in references_list or [metrics]]),
            }
        )
        rows["lesions"] += [{**taxonomy, **row} for row in metrics.lesion_rows_list]
        rows["components"] += [{**taxonomy, **row} for row in metrics.component_rows_list]
    return rows


def _score_scan_job(args: tuple) -> dict[str, list[dict]]:
    manifest, prompts_list, submission_path, dataset_names_list = args
    return score_scan(manifest, prompts_list, Submission(submission_path, dataset_names_list))


@dataclass
class ScopeTables:
    scores: pd.DataFrame
    size_scores: pd.DataFrame
    grounding: pd.DataFrame
    summary: pd.DataFrame


def _scope_tables(prompts: pd.DataFrame, lesions: pd.DataFrame, components: pd.DataFrame) -> ScopeTables:
    scores = model_scores(prompts, lesions)
    grounding = grounding_scores(grounded_units(prompts))
    return ScopeTables(
        scores=scores,
        size_scores=size_scores(size_units(prompts, lesions, components), scores),
        grounding=grounding,
        summary=summary(scores, grounding),
    )


def evaluate(
    manifests_list: list[Manifest],
    known_manifests_list: list[Manifest],
    submission_path: Path,
    split: str = "test",
    subset: str = "full",
    workers: int = 1,
) -> tuple[dict[str, Any], Tables]:
    """The metrics of a submission on a split of the datasets of ``manifests_list``. Its files must all be prompts of
    ``known_manifests_list``, every dataset of the data directory, so that a typo is caught whatever is scored."""
    known_names_list = [manifest.dataset for manifest in known_manifests_list]
    submission = Submission(submission_path, known_names_list)
    if submission.ignored_list:
        n_ignored, examples_list = len(submission.ignored_list), submission.ignored_list[:3]
        logger.warning(f"{n_ignored} files of the submission ignored, not .nii.gz or .nii masks: e.g. {examples_list}")
    known_keys = {
        (p.dataset, p.scan_id, p.prompt_id) for manifest in known_manifests_list for p in load_prompts(manifest)
    }
    unknown_list = sorted(set(submission.key_to_name) - known_keys)
    if unknown_list:
        raise SubmissionError(f"{len(unknown_list)} masks of unknown prompts, e.g. {unknown_list[:3]}")

    jobs_list = []
    scan_to_lesion_count: dict[tuple[str, str], int] = {}
    for manifest in manifests_list:
        scan_to_prompts: dict[str, list[Prompt]] = defaultdict(list)
        scan_to_lesion_ids: dict[str, set[int]] = defaultdict(set)
        prompts_list = load_prompts(manifest)
        for prompt in prompts_list:
            scan_to_lesion_ids[prompt.scan_id].update(prompt.lesion_ids)
        for prompt in select(manifest.dataset, prompts_list, split, subset, "prompt"):
            scan_to_prompts[prompt.scan_id].append(prompt)
        scan_to_lesion_count.update({(manifest.dataset, scan): len(ids) for scan, ids in scan_to_lesion_ids.items()})
        jobs_list += [(manifest, ps, submission_path, known_names_list) for ps in scan_to_prompts.values()]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results_list = list(pool.map(_score_scan_job, jobs_list, chunksize=1))
    else:
        results_list = [score_scan(manifest, ps, submission) for manifest, ps, _, _ in jobs_list]

    tables = {
        name: pd.DataFrame([row for result in results_list for row in result[name]])
        for name in ("prompts", "lesions", "components")
    }
    tables["prompts"]["scan_lesion_count"] = [
        scan_to_lesion_count[key] for key in zip(tables["prompts"]["dataset"], tables["prompts"]["scan_id"])
    ]
    if tables["components"].empty:
        tables["components"] = pd.DataFrame(
            columns=[*TAXONOMY_COLUMNS, "pred_idx", "volume_mm3", "lesion_share", "false_positive", "gt_idx"]
            + ["overlap_mm3"]
        )
    tables["components"]["gt_idx"] = tables["components"]["gt_idx"].astype("Int64")
    scope_to_rows = {
        m.dataset: {name: t[t["dataset"] == m.dataset] for name, t in tables.items()} for m in manifests_list
    }
    if len(manifests_list) > 1:
        scope_to_rows[POOLED] = tables
    scope_to_tables = {
        scope: _scope_tables(t["prompts"], t["lesions"], t["components"]) for scope, t in scope_to_rows.items()
    }
    prompts = tables["prompts"]
    result = {
        "task": "seg",
        "scorer_version": __version__,
        "split": split,
        "subset": subset,
        "datasets": [{"name": m.dataset, "version": m.version} for m in manifests_list],
        "submission": {
            "path": submission_path.name,
            "n_prompts": len(prompts),
            "n_missing": int(prompts["missing"].sum()),
            "n_scans": int(prompts[["dataset", "scan_id"]].drop_duplicates().shape[0]),
        },
        "scopes": {
            scope: {"summary": _rows_json(t.summary, ("row", "organ")), "scores": _rows_json(t.scores, SCORE_KEYS)}
            for scope, t in scope_to_tables.items()
        },
    }
    return result, Tables(prompts, tables["lesions"], tables["components"], scope_to_tables)


def _number(value: Any) -> float | None:
    return None if pd.isna(value) else float(value)


def _rows_json(table: pd.DataFrame, key_list: tuple[str, ...]) -> list[dict[str, Any]]:
    return [{**dict(zip(key_list, key)), **{k: _number(v) for k, v in row.items()}} for key, row in table.iterrows()]


def _category_label(category: str, wording: str) -> str:
    if category == ALL:
        return "Grounded"
    if category == WHOLE_ORGAN:
        return CATEGORY_NAMES[category]
    if category == SCAN_LESIONS_CATEGORY:
        return f"Single lesion · {wording}"
    return f"{CATEGORY_NAMES[category]} · {wording}"


def _percent(value: Any, signed: bool = False) -> str:
    if pd.isna(value):
        return "–"
    return f"{100 * value:+.1f}" if signed else f"{100 * value:.1f}"


def _ordered(rows: pd.DataFrame) -> pd.DataFrame:
    order = {WHOLE_ORGAN: 0, SINGLE_LESION: 1, SCAN_LESIONS_CATEGORY: 2, MULTIPLE_LESIONS: 3, ALL: 4}
    return rows.sort_index(key=lambda index: index.map(order) if index.name == "category" else index)


def _scope_markdown(name: str, t: ScopeTables) -> list[str]:
    lines_list = [f"## {name}", "", "| | n | Dice | F1 |", "|---|---:|---:|---:|"]
    for row_name, row in t.summary.xs(GLOBAL_ORGAN, level="organ").iterrows():
        signed = row_name == SUMMARY_ROWS[-1]
        lines_list.append(
            f"| {row_name} | {int(row['n'])} | {_percent(row['dice'], signed)} | {_percent(row['f1'], signed)} |"
        )
    lines_list += ["", "| Category | n | Dice | F1 |", "|---|---:|---:|---:|"]
    for (category, wording), row in _ordered(t.scores.xs(GLOBAL_ORGAN, level="organ")).iterrows():
        cells = [_percent(row["dice"]), _percent(row["f1"])]
        lines_list.append(f"| {_category_label(category, wording)} | {int(row['n'])} | " + " | ".join(cells) + " |")
    if not t.grounding.empty:
        header = "| Grounding benefit | n | Dice | Dice (whole-organ pred.) | Benefit | F1 | F1 (whole-organ pred.) "
        header += "| Benefit |"
        lines_list += ["", header, "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for (category, wording), row in _ordered(t.grounding.xs(GLOBAL_ORGAN, level="organ")).iterrows():
            cells = [_percent(row["dice"]), _percent(row["dice_whole_organ_pred"]), _percent(row["benefit_dice"], True)]
            cells += [_percent(row["f1"]), _percent(row["f1_whole_organ_pred"]), _percent(row["benefit_f1"], True)]
            label = _category_label(category, wording)
            lines_list.append(f"| {label} | {int(row['n'])} | " + " | ".join(cells) + " |")
    return [*lines_list, ""]


def markdown(result: dict[str, Any], tables: Tables) -> str:
    datasets = ", ".join(f"{d['name']} {d['version']}" for d in result["datasets"])
    submission = result["submission"]
    counts = (
        f"Submission `{submission['path']}`: {submission['n_prompts']} prompts on {submission['n_scans']} scans, "
        f"{submission['n_missing']} without a mask (scored as empty predictions)."
    )
    legend = (
        "All organs pooled, each weighted by its units. Scores in %. A unit is the whole-organ prompts of an organ "
        "in a scan, or a target (the lesions a prompt designates in a scan) under one wording, its paraphrases "
        "averaged; n counts them. Grounded: per organ, the mean of its categories and wordings, each counting once. "
        "All prompts: Whole organ and Grounded, weighted by their units. Grounded (whole-organ pred.): the "
        "predictions of the organ's whole-organ prompts scored on the grounded prompts; grounding benefit: Grounded "
        "minus that reference. Per organ and per lesion size: summary.csv, scores.csv, grounding.csv, "
        "scores_by_size.csv."
    )
    lines_list = [
        "# LesionCompass Benchmark: segmentation",
        "",
        f"Split: {result['split']} ({result['subset']}). Datasets: {datasets}. Scorer {result['scorer_version']}.",
        "",
        counts,
        "",
        legend,
        "",
    ]
    for scope, scope_tables in reversed(tables.scope_to_tables.items()):
        lines_list += _scope_markdown("Pooled" if scope == POOLED else scope, scope_tables)
    return "\n".join(lines_list)


def write_report(result: dict[str, Any], tables: Tables, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    (out_dir / "metrics.md").write_text(markdown(result, tables))
    tables.prompts.to_csv(out_dir / "prompts.csv", index=False)
    tables.lesions.to_csv(out_dir / "lesions.csv", index=False)
    tables.components.to_csv(out_dir / "components.csv", index=False)
    for name in ("summary", "scores", "grounding", "size_scores"):
        filename = "scores_by_size" if name == "size_scores" else name
        scope_to_table = {scope: getattr(t, name) for scope, t in tables.scope_to_tables.items()}
        pd.concat(scope_to_table, names=["scope"]).to_csv(out_dir / f"{filename}.csv")
