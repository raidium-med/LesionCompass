"""The categories of the prompts, and the short subsets of the val and test splits (Sec. 4 of the paper).

A prompt's category -- whole organ, single lesion, multiple lesions -- is decided over every prompt of its scan: a
prompt naming the whole organ, with no size, is `whole_organ` when it covers every lesion of the organ.

The short subset of the prompts keeps every val and test scan and, for each organ of a scan, one prompt per category
it has. Within a cell (scan, organ, category) the wording picked least often so far for that organ and category in
the split is taken, so a rare wording keeps its share; its masks are taken in turn; the text is the first of the
mask's paraphrases. The short subset of the questions keeps, for each val and test scan and tier, one closed question
and one multiple choice, picked down a list of levels so that it keeps the full split's mix. Neither rule reads a
text: the same dataset gives the same subsets.
"""

from collections import Counter, defaultdict
from collections.abc import Callable
from typing import Any

SHORT_SPLITS = ("val", "test")
WHOLE_ORGAN, SINGLE_LESION, MULTIPLE_LESIONS = "whole_organ", "single_lesion", "multiple_lesions"
WORDING_ORDER = (
    "basic",
    "measured",
    "relative (discriminating)",
    "relative (non-discriminating)",
    "multiple",
    "bilateral",
    "noun_final",
)
# The paper's name (Tab. 9) of each (category, wording) a prompt can have.
CATEGORY_WORDING_TO_PAPER_NAME = {
    (WHOLE_ORGAN, "basic"): "Organ (name)",
    (WHOLE_ORGAN, "noun_final"): "Organ (adjective)",
    (WHOLE_ORGAN, "bilateral"): "Bilateral",
    (SINGLE_LESION, "basic"): "Region",
    (SINGLE_LESION, "relative (non-discriminating)"): "Region + Position (optional)",
    (SINGLE_LESION, "relative (discriminating)"): "Region + Position (required)",
    (SINGLE_LESION, "measured"): "Region + Size",
    (MULTIPLE_LESIONS, "basic"): "Region",
    (MULTIPLE_LESIONS, "relative (non-discriminating)"): "Region + Position",
    (MULTIPLE_LESIONS, "bilateral"): "Bilateral",
    (MULTIPLE_LESIONS, "multiple"): "Multiple (stated)",
}


def wording(info: dict[str, Any]) -> str:
    """A prompt's wording, `relative` split by whether the position singles its lesion out (`discriminating`)."""
    name = str(info.get("wording", "other"))
    if "discriminating" in info:
        return f"{name} ({'discriminating' if info['discriminating'] else 'non-discriminating'})"
    return name


def _wording_rank(name: str) -> tuple[int, str]:
    return (WORDING_ORDER.index(name), "") if name in WORDING_ORDER else (len(WORDING_ORDER), name)


def categories(scan_prompts_list: list[dict[str, Any]]) -> list[str]:
    """The category of each prompt of one scan (``info`` and ``lesion_ids``), in order."""
    organ_to_ids: dict[str, set[int]] = defaultdict(set)
    for prompt in scan_prompts_list:
        organ_to_ids[str(prompt["info"].get("organ"))].update(prompt["lesion_ids"])
    categories_list = []
    for prompt in scan_prompts_list:
        info, ids = prompt["info"], set(prompt["lesion_ids"])
        names_whole_organ = (info.get("scope") == "organ" or info.get("wording") == "noun_final") and info.get(
            "wording"
        ) != "measured"
        if names_whole_organ and ids == organ_to_ids[str(info.get("organ"))]:
            categories_list.append(WHOLE_ORGAN)
        else:
            categories_list.append(SINGLE_LESION if len(ids) == 1 else MULTIPLE_LESIONS)
    return categories_list


def paper_wording(category: str, info: dict[str, Any]) -> str:
    key = (category, wording(info))
    if key not in CATEGORY_WORDING_TO_PAPER_NAME:
        raise ValueError(f"A {category} prompt worded {key[1]!r} has no name in the paper")
    return CATEGORY_WORDING_TO_PAPER_NAME[key]


def _pick(rows_list: list[dict[str, Any]], wording_to_picks: Counter) -> tuple[dict[str, Any], str]:
    """The least picked wording of the cell, its masks in turn, and the first paraphrase written of the mask."""
    chosen = min({wording(row["info"]) for row in rows_list}, key=lambda w: (wording_to_picks[w], _wording_rank(w)))
    masks_list = sorted({tuple(sorted(row["lesion_ids"])) for row in rows_list if wording(row["info"]) == chosen})
    mask = masks_list[wording_to_picks[chosen] % len(masks_list)]
    candidates_list = [
        row for row in rows_list if tuple(sorted(row["lesion_ids"])) == mask and wording(row["info"]) == chosen
    ]
    return min(candidates_list, key=lambda row: row["index"]), chosen


def short_prompts(prompts_list: list[dict[str, Any]]) -> set[tuple[str, int]]:
    """The short subset of the val and test prompts of one dataset, as ``(scan_id, index)``.

    ``prompts_list`` holds every prompt: ``scan_id``, ``split``, ``index`` (its rank in the scan), ``info``,
    ``lesion_ids`` and ``category``.
    """
    group_to_scan_to_rows: dict[tuple[str, str, str], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in prompts_list:
        if row["split"] in SHORT_SPLITS:
            group = (row["split"], str(row["info"].get("organ")), row["category"])
            group_to_scan_to_rows[group][row["scan_id"]].append(row)
    chosen: set[tuple[str, int]] = set()
    for scan_to_rows in group_to_scan_to_rows.values():
        wording_to_picks: Counter = Counter()
        for scan_id in sorted(scan_to_rows):
            row, picked = _pick(scan_to_rows[scan_id], wording_to_picks)
            wording_to_picks[picked] += 1
            chosen.add((scan_id, row["index"]))
    return chosen


_Level = Callable[[dict[str, Any]], str]
FORMAT_TO_LEVELS: dict[str, tuple[_Level, ...]] = {
    "closed": (lambda qa: qa["answer"], lambda qa: qa["family"], lambda qa: qa.get("distance") or ""),
    "mcq": (lambda qa: qa["family"], lambda qa: str(qa["answer_index"])),
}
TIERS = ("main", "simple")


def _paths(qa: dict[str, Any], levels: tuple[_Level, ...]) -> list[tuple[str, ...]]:
    """Every prefix of the question's values down ``levels``, the empty one included."""
    values = tuple(level(qa) for level in levels)
    return [values[:depth] for depth in range(len(values) + 1)]


def _pick_question(
    qa_list: list[dict[str, Any]], levels: tuple[_Level, ...], path_to_picks: Counter, path_to_count: Counter
) -> dict[str, Any]:
    """Down ``levels``, the value furthest behind its share of the full split below the values chosen above it, then
    the questions left in turn, in order. ``path_to_count`` counts the prefixes of every question of the split,
    ``path_to_picks`` those of the questions chosen."""
    path: tuple[str, ...] = ()
    for level in levels:
        value = max(
            sorted({level(qa) for qa in qa_list}),
            key=lambda v: path_to_count[(*path, v)] / path_to_count[path] * (path_to_picks[path] + 1)
            - path_to_picks[(*path, v)],
        )
        path = (*path, value)
        qa_list = [qa for qa in qa_list if level(qa) == value]
    chosen = qa_list[path_to_picks[path] % len(qa_list)]
    for prefix in _paths(chosen, levels):
        path_to_picks[prefix] += 1
    return chosen


def short_questions(split_to_scans: dict[str, list[tuple[str, list[dict[str, Any]]]]]) -> set[str]:
    """The ids of the short subset of the val and test questions, from ``split -> [(scan_id, questions)]``."""
    chosen: set[str] = set()
    for split in SHORT_SPLITS:
        scans_list = sorted(split_to_scans.get(split, []), key=lambda pair: pair[0])
        for tier in TIERS:
            for answer_format, levels in FORMAT_TO_LEVELS.items():
                per_scan_list = [
                    [qa for qa in qa_list if qa["tier"] == tier and qa["format"] == answer_format]
                    for _, qa_list in scans_list
                ]
                path_to_count = Counter(
                    path for qa_list in per_scan_list for qa in qa_list for path in _paths(qa, levels)
                )
                path_to_picks: Counter = Counter()
                for qa_list in per_scan_list:
                    if qa_list:
                        chosen.add(_pick_question(qa_list, levels, path_to_picks, path_to_count)["id"])
    return chosen
