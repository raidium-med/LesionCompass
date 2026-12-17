"""Score a VQA submission and write `metrics.json`, `metrics.md` and `questions.csv`."""

import csv
import json
from pathlib import Path
from typing import Any

from lesioncompass.benchmark import __version__
from lesioncompass.benchmark.data import Manifest, select
from lesioncompass.benchmark.vqa.metrics import COLUMNS, Scored, breakdowns, score_questions, summarize
from lesioncompass.benchmark.vqa.questions import Question, load_questions
from lesioncompass.benchmark.vqa.submission import SubmissionError, read_submission

POOLED = "pooled"
COLUMN_NAMES = {
    "simple": "Simple",
    "closed": "Closed",
    "mcq": "MCQ",
    "open": "Open",
    "micro": "Micro",
    "macro": "Macro",
}
BREAKDOWN_NAMES = {"family": "Family", "organ": "Organ", "size_band": "Lesion size"}
QUESTION_COLUMNS = (
    "dataset",
    "id",
    "scan_id",
    "tier",
    "format",
    "family",
    "organ",
    "size_band",
    "answer",
    "submitted_answer",
    "correct",
    "prior_correct",
    "missing",
)


def evaluate(
    manifests_list: list[Manifest],
    known_manifests_list: list[Manifest],
    submission_path: Path,
    split: str = "test",
    subset: str = "full",
) -> tuple[dict[str, Any], list[Scored]]:
    """The metrics of a submission on a split of the datasets of ``manifests_list``. Its ids must all be questions of
    ``known_manifests_list``, every dataset of the data directory, so that a typo is caught whatever is scored."""
    id_to_submitted = read_submission(submission_path)
    known_ids = {question.id for manifest in known_manifests_list for question in load_questions(manifest)}
    unknown_list = sorted(set(id_to_submitted) - known_ids)
    if unknown_list:
        raise SubmissionError(f"{len(unknown_list)} answers to unknown questions, e.g. {unknown_list[:3]}")
    dataset_to_questions: dict[str, list[Question]] = {}
    for manifest in manifests_list:
        dataset_to_questions[manifest.dataset] = select(
            manifest.dataset, load_questions(manifest), split, subset, "question"
        )
    dataset_to_scored = {name: score_questions(qs, id_to_submitted) for name, qs in dataset_to_questions.items()}
    scope_to_scored = dict(dataset_to_scored)
    if len(dataset_to_scored) > 1:
        scope_to_scored[POOLED] = [s for scored_list in dataset_to_scored.values() for s in scored_list]
    all_scored_list = [s for scored_list in dataset_to_scored.values() for s in scored_list]
    result = {
        "task": "vqa",
        "scorer_version": __version__,
        "split": split,
        "subset": subset,
        "datasets": [{"name": m.dataset, "version": m.version} for m in manifests_list],
        "submission": {
            "path": submission_path.name,
            "n_questions": len(all_scored_list),
            "n_missing": sum(not s.answered for s in all_scored_list),
            "n_unreadable": sum(s.answer is None for s in all_scored_list),
        },
        "scopes": {
            scope: {**summarize(scored_list), "breakdowns": breakdowns(scored_list)}
            for scope, scored_list in scope_to_scored.items()
        },
    }
    return result, all_scored_list


def _percent(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.1f}"


def _with_interval(value: float | None, interval: list[float] | None, signed: bool = False) -> str:
    if value is None:
        return "–"
    text = f"{100 * value:+.1f}" if signed else f"{100 * value:.1f}"
    if interval is None:
        return text
    return f"{text} [{100 * interval[0]:.1f}, {100 * interval[1]:.1f}]"


def _scope_markdown(name: str, scope: dict[str, Any]) -> list[str]:
    columns = scope["columns"]
    present_list = [c for c in COLUMNS if columns[c]["n"]]
    rows_list = [
        ("Submission", lambda c: _with_interval(columns[c]["accuracy"], columns[c]["interval"])),
        ("Chance", lambda c: _percent(columns[c]["chance"])),
        ("Per-question-type prior", lambda c: _percent(columns[c]["prior"])),
        (
            "Gain over the prior",
            lambda c: _with_interval(
                columns[c]["gain_over_prior"]["value"], columns[c]["gain_over_prior"]["interval"], signed=True
            ),
        ),
        ("Unreadable", lambda c: _percent(columns[c]["unreadable"])),
        ("Questions", lambda c: str(columns[c]["n"])),
    ]
    lines_list = [
        f"## {name}",
        "",
        f"{scope['n_questions']} questions on {scope['n_scans']} scans.",
        "",
        "| | " + " | ".join(COLUMN_NAMES[c] for c in present_list) + " |",
        "|---|" + "---:|" * len(present_list),
    ]
    lines_list += [f"| {label} | " + " | ".join(cell(c) for c in present_list) + " |" for label, cell in rows_list]
    if scope["entry_check"] is not None:
        verdict = "passed" if scope["entry_check"] else "failed: the simple tier's interval reaches chance"
        lines_list += ["", f"Entry check (simple tier above chance): {verdict}."]
    for key, title in BREAKDOWN_NAMES.items():
        rows = [row for row in scope["breakdowns"] if row["by"] == key]
        if not rows:
            continue
        lines_list += [
            "",
            f"### Main tier by {title.lower()}",
            "",
            f"| Format | {title} | n | Accuracy | Chance | Per-question-type prior |",
        ]
        lines_list.append("|---|---|---:|---:|---:|---:|")
        lines_list += [
            f"| {COLUMN_NAMES[row['format']]} | {row['value']} | {row['n']} | {_percent(row['accuracy'])} | "
            f"{_percent(row['chance'])} | {_percent(row['prior'])} |"
            for row in rows
        ]
    return [*lines_list, ""]


def markdown(result: dict[str, Any]) -> str:
    datasets = ", ".join(f"{d['name']} {d['version']}" for d in result["datasets"])
    submission = result["submission"]
    counts = (
        f"Submission `{submission['path']}`: {submission['n_questions']} questions, {submission['n_missing']} "
        f"unanswered, {submission['n_unreadable']} unreadable (unanswered included), all counted wrong."
    )
    legend = (
        "Accuracy (%) with its 95 % interval over scans. Micro: over the main questions; Macro: mean of the formats. "
        "Chance: one half on yes / no questions, one over the number of options on multiple choices. "
        "Per-question-type prior: the training split's most frequent answer per question type."
    )
    lines_list = [
        "# LesionCompass Benchmark: VQA",
        "",
        f"Split: {result['split']} ({result['subset']}). Datasets: {datasets}. Scorer {result['scorer_version']}.",
        "",
        counts,
        "",
        legend,
        "",
    ]
    for scope, summary in result["scopes"].items():
        lines_list += _scope_markdown("Pooled" if scope == POOLED else scope, summary)
    return "\n".join(lines_list)


def write_report(result: dict[str, Any], scored_list: list[Scored], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    (out_dir / "metrics.md").write_text(markdown(result))
    with (out_dir / "questions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(QUESTION_COLUMNS)
        for s in scored_list:
            q = s.question
            writer.writerow(
                [q.dataset, q.id, q.scan_id, q.tier, q.format, q.family, q.organ, q.size_band or "", q.answer]
                + [s.answer or "", int(s.correct), int(s.prior_correct), int(not s.answered)]
            )
