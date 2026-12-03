"""The categories of the prompts, and the short subsets of the val and test splits (Sec. 4 of the paper).

A prompt's category -- whole organ, single lesion, multiple lesions -- is decided over every prompt of its scan: a
prompt naming the whole organ, with no size, is `whole_organ` when it covers every lesion of the organ.

The short subset of the prompts keeps every val and test scan and, for each organ of a scan, one prompt per category
it has. Within a cell (scan, organ, category) the wording picked least often so far for that organ and category in
the split is taken, so a rare wording keeps its share; the lesions turn with that wording's count; the text is the
first of the mask's paraphrases. The short subset of the questions keeps, for each val and test scan and tier, one
closed question and one multiple choice, picked down a list of levels so that it keeps the full split's mix. Neither
rule reads a text: the same dataset gives the same subsets.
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
PAPER_WORDING = {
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
    if key not in PAPER_WORDING:
        raise ValueError(f"A {category} prompt worded {key[1]!r} has no name in the paper")
    return PAPER_WORDING[key]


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
    split_to_scan_to_rows: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in prompts_list:
        if row["split"] in SHORT_SPLITS:
            split_to_scan_to_rows[row["split"]][row["scan_id"]].append(row)
    chosen: set[tuple[str, int]] = set()
    for split in SHORT_SPLITS:
        cell_to_picks: dict[tuple[str, str], Counter] = defaultdict(Counter)
        scan_to_rows = split_to_scan_to_rows.get(split, {})
        for scan_id in sorted(scan_to_rows):
            cell_to_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for row in scan_to_rows[scan_id]:
                cell_to_rows[(str(row["info"].get("organ")), row["category"])].append(row)
            for cell, rows_list in sorted(cell_to_rows.items(), key=lambda pair: _cell_key(pair[0])):
                row, picked = _pick(rows_list, cell_to_picks[cell])
                cell_to_picks[cell][picked] += 1
                chosen.add((scan_id, row["index"]))
    return chosen


# The order cells are visited in: by organ, then by the eval's block name (global, group, single).
_CATEGORY_TO_BLOCK = {WHOLE_ORGAN: "global", MULTIPLE_LESIONS: "group", SINGLE_LESION: "single"}


def _cell_key(cell: tuple[str, str]) -> tuple[str, str]:
    organ, category = cell
    return organ, _CATEGORY_TO_BLOCK[category]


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
    qa_list: list[dict[str, Any]], levels: tuple[_Level, ...], picks: Counter, full: Counter
) -> dict[str, Any]:
    """Down ``levels``, the value furthest behind its share of the full split below the values chosen above it, then
    the questions left in turn, in order. ``full`` counts the prefixes of every question of the split, ``picks``
    those of the questions chosen."""
    path: tuple[str, ...] = ()
    for level in levels:
        value = max(
            sorted({level(qa) for qa in qa_list}),
            key=lambda v: full[(*path, v)] / full[path] * (picks[path] + 1) - picks[(*path, v)],
        )
        path = (*path, value)
        qa_list = [qa for qa in qa_list if level(qa) == value]
    chosen = qa_list[picks[path] % len(qa_list)]
    for prefix in _paths(chosen, levels):
        picks[prefix] += 1
    return chosen


def short_questions(split_to_scans: dict[str, list[tuple[str, list[dict[str, Any]]]]]) -> set[str]:
    """The ids of the short subset of the val and test questions, from ``split -> [(scan_id, questions)]``."""
    chosen: set[str] = set()
    for split in SHORT_SPLITS:
        scans_list = sorted(split_to_scans.get(split, []), key=lambda pair: pair[0])
        for tier in TIERS:
            scan_to_qa = {
                scan_id: [qa for qa in qa_list if qa["tier"] == tier and qa["format"] in FORMAT_TO_LEVELS]
                for scan_id, qa_list in scans_list
            }
            format_to_full: dict[str, Counter] = defaultdict(Counter)
            for qa in (qa for qa_list in scan_to_qa.values() for qa in qa_list):
                format_to_full[qa["format"]].update(_paths(qa, FORMAT_TO_LEVELS[qa["format"]]))
            format_to_picks: dict[str, Counter] = defaultdict(Counter)
            for qa_list in scan_to_qa.values():
                for answer_format, levels in FORMAT_TO_LEVELS.items():
                    candidates_list = [qa for qa in qa_list if qa["format"] == answer_format]
                    if candidates_list:
                        qa = _pick_question(
                            candidates_list, levels, format_to_picks[answer_format], format_to_full[answer_format]
                        )
                        chosen.add(qa["id"])
    return chosen
