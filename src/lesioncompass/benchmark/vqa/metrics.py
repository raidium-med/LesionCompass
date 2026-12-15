"""VQA metrics as the paper reports them.

A question is right when the answer read from the submission (`parse.parse_answer`) equals the canonical one; an
answer that cannot be read, or is missing, is wrong. Per scope (each dataset, and the datasets pooled):

- **Columns**: the simple tier's accuracy, then the main tier's on closed, multiple-choice and open questions, their
  micro average (over the main questions) and macro average (over the formats).
- **References**: chance (one half on closed questions, one over the number of options on multiple choices) and the
  per-question-type prior (`prior_answer`), with the submission's gain over the prior.
- **Intervals**: 95 % percentile intervals over 1,000 resamples of the scans, the questions of one scan not being
  independent. The simple tier passes the entry check when its interval lies above chance.
- **Breakdowns**: the main tier's accuracy per format and family, organ, or size of the lesion the answer hinges on.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from lesioncompass.benchmark.vqa.parse import parse_answer
from lesioncompass.benchmark.vqa.questions import FORMATS, Question

N_BOOTSTRAP = 1000
BASE_COLUMNS = ("simple", *FORMATS)
COLUMNS = (*BASE_COLUMNS, "micro", "macro")
BREAKDOWN_KEYS = ("family", "organ", "size_band")
_RIGHT, _PRIOR, _N, _UNREAD = range(4)


@dataclass(frozen=True)
class Scored:
    """One question, the text submitted for it (None when missing or null) and the answer read from that text."""

    question: Question
    submitted: str | None
    answered: bool
    answer: str | None

    @property
    def correct(self) -> bool:
        return self.answer == self.question.answer

    @property
    def prior_correct(self) -> bool:
        return self.question.prior_answer == self.question.answer

    @property
    def column(self) -> str:
        return "simple" if self.question.tier == "simple" else self.question.format


def score_questions(questions_list: list[Question], id_to_submitted: dict[str, str | None]) -> list[Scored]:
    scored_list = []
    for question in questions_list:
        submitted = id_to_submitted.get(question.id)
        answer = parse_answer(submitted, question.format, question.options, question.family, question.organ)
        scored_list.append(Scored(question, submitted, question.id in id_to_submitted, answer))
    return scored_list


def _rates(totals: np.ndarray, macro_formats_list: list[int]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The accuracy and the prior's accuracy of every column, from sums of shape (..., base column, quantity)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        column_to_rates = {
            column: (totals[..., i, _RIGHT] / totals[..., i, _N], totals[..., i, _PRIOR] / totals[..., i, _N])
            for i, column in enumerate(BASE_COLUMNS)
        }
        main = totals[..., 1:, :].sum(axis=-2)
        column_to_rates["micro"] = (main[..., _RIGHT] / main[..., _N], main[..., _PRIOR] / main[..., _N])
    format_rates_list = [column_to_rates[BASE_COLUMNS[i]] for i in macro_formats_list]
    column_to_rates["macro"] = tuple(
        np.mean(np.stack([rates[k] for rates in format_rates_list]), axis=0) if format_rates_list else np.nan
        for k in (0, 1)
    )
    return column_to_rates


def _interval(values: np.ndarray) -> list[float] | None:
    values = values[np.isfinite(values)]
    return [float(q) for q in np.percentile(values, [2.5, 97.5])] if values.size else None


def _chance(scored_list: list[Scored], column: str) -> float | None:
    chances_list = [s.question.chance for s in scored_list if s.column == column]
    if column in ("micro", "macro", "open") or not chances_list:
        return None
    return float(np.mean(chances_list))


def summarize(scored_list: list[Scored], seed: int = 0) -> dict[str, Any]:
    """Every column of one scope, with its interval, its references and the simple tier's entry check."""
    scans_list = sorted({(s.question.dataset, s.question.scan_id) for s in scored_list})
    scan_to_index = {scan: i for i, scan in enumerate(scans_list)}
    sums = np.zeros((len(scans_list), len(BASE_COLUMNS), 4))
    column_to_missing: dict[str, int] = defaultdict(int)
    for s in scored_list:
        index = scan_to_index[(s.question.dataset, s.question.scan_id)]
        sums[index, BASE_COLUMNS.index(s.column)] += (s.correct, s.prior_correct, 1, s.answer is None)
        column_to_missing[s.column] += not s.answered
    totals = sums.sum(axis=0)
    macro_formats_list = [i for i in range(1, len(BASE_COLUMNS)) if totals[i, _N] > 0]
    point = _rates(totals, macro_formats_list)
    draws = np.random.default_rng(seed).integers(0, len(scans_list), size=(N_BOOTSTRAP, len(scans_list)))
    drawn = _rates(sums[draws].sum(axis=1), macro_formats_list)

    columns: dict[str, Any] = {}
    for column in COLUMNS:
        if column in BASE_COLUMNS:
            counts = totals[BASE_COLUMNS.index(column)]
        else:
            counts = totals[macro_formats_list].sum(axis=0) if macro_formats_list else np.zeros(4)
        is_average = column in ("micro", "macro")
        missing = sum(column_to_missing[c] for c in FORMATS) if is_average else column_to_missing[column]
        n = int(counts[_N])
        if n == 0:
            columns[column] = {"n": 0}
            continue
        accuracy, prior = (float(value) for value in point[column])
        columns[column] = {
            "n": n,
            "accuracy": accuracy,
            "interval": _interval(drawn[column][0]),
            "unreadable": float(counts[_UNREAD] / n),
            "missing": missing,
            "chance": _chance(scored_list, column),
            "prior": prior,
            "gain_over_prior": {"value": accuracy - prior, "interval": _interval(drawn[column][0] - drawn[column][1])},
        }
    simple = columns["simple"]
    entry_check = None
    if simple["n"]:
        entry_check = simple["interval"] is not None and simple["interval"][0] > simple["chance"]
    return {"n_scans": len(scans_list), "n_questions": len(scored_list), "columns": columns, "entry_check": entry_check}


def breakdowns(scored_list: list[Scored]) -> list[dict[str, Any]]:
    """The main tier's accuracy per format and value of each breakdown key, with chance and the prior's accuracy."""
    rows_list = []
    main_list = [s for s in scored_list if s.question.tier == "main"]
    for key in BREAKDOWN_KEYS:
        groups: dict[tuple[str, str], list[Scored]] = defaultdict(list)
        for s in main_list:
            value = getattr(s.question, key)
            if value is not None:
                groups[(s.question.format, value)].append(s)
        for (fmt, value), group in sorted(groups.items(), key=lambda item: (FORMATS.index(item[0][0]), item[0][1])):
            chances_list = [s.question.chance for s in group]
            rows_list.append(
                {
                    "by": key,
                    "format": fmt,
                    "value": value,
                    "n": len(group),
                    "accuracy": float(np.mean([s.correct for s in group])),
                    "chance": None if fmt == "open" else float(np.mean(chances_list)),
                    "prior": float(np.mean([s.prior_correct for s in group])),
                    "unreadable": float(np.mean([s.answer is None for s in group])),
                }
            )
    return rows_list
