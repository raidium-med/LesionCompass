"""The grounding benefit, and the summary of the paper's segmentation tables.

A grounded prompt (single or multiple lesions) is also scored with the predictions of its organ's whole-organ prompts,
against its own target; the mean of those scores is its whole-organ reference, and the grounding benefit is its own
score minus that reference. A model that ignores the location, and whose prediction the extra words leave unchanged,
gains nothing; one that reads it improves on the reference whenever the organ holds other lesions. A grounded prompt
whose organ has no whole-organ prompt in the scan takes its own score as reference: no gain, no loss.

Both are aggregated as the scores: per target, per category and organ, then per organ over its categories, each
counting once, and over the organs weighted by their targets. The single-lesion prompts are also split by whether
their scan (volume) holds one lesion or several, as in the paper's Tab. 2.
"""

import pandas as pd

from lesioncompass.benchmark.seg.prompts import SINGLE_LESION, WHOLE_ORGAN
from lesioncompass.benchmark.seg.scores import (
    ALL,
    GLOBAL_ORGAN,
    LESION_CATEGORIES,
    SCORE_KEY_COLUMNS,
    TARGET_KEY_COLUMNS,
    all_lesion_categories,
)

REFERENCE_COLUMNS = ("dice", "f1", "dice_whole_organ_pred", "f1_whole_organ_pred")
SCAN_LESIONS_CATEGORY = "single_lesion_by_scan"
ONE_LESION_SCAN, SEVERAL_LESION_SCAN = "Single-lesion volume", "Multi-lesion volume"
SUMMARY_ROWS = ("All prompts", "Whole organ", "Grounded", "Grounded (whole-organ pred.)", "Grounding benefit")


def prompt_f1(prompts: pd.DataFrame) -> pd.Series:
    recall = prompts["tp"] / (prompts["tp"] + prompts["fn"])
    precision = ((prompts["n_pred"] - prompts["fp"]) / prompts["n_pred"]).where(prompts["n_pred"] > 0, 0.0)
    return (2 * precision * recall / (precision + recall)).fillna(0.0)


def grounded_units(prompts: pd.DataFrame) -> pd.DataFrame:
    """The targets of the grounded prompts, their scores and references averaged over paraphrases."""
    grounded = prompts[prompts["category"].isin(LESION_CATEGORIES)]
    grounded = grounded.assign(f1=prompt_f1(grounded))
    grouped = grounded.groupby(list(TARGET_KEY_COLUMNS), dropna=False)
    columns_list = ["scan_lesion_count", "n_whole_organ_prompts"]
    return grouped[list(REFERENCE_COLUMNS)].mean().join(grouped[columns_list].min()).reset_index()


def _means(units: pd.DataFrame, key_list: list[str]) -> pd.DataFrame:
    grouped = units.groupby(key_list)
    return grouped[list(REFERENCE_COLUMNS)].mean().join(grouped.size().rename("n"))


def _by_scan(units: pd.DataFrame, group: str) -> pd.DataFrame | None:
    """The single-lesion targets of the scans with one lesion, or several, aggregated as a category's rows. A scan
    whose only lesion has no whole-organ prompt holds an unplaced lesion near it: it counts in neither group."""
    single = units[units["category"] == SINGLE_LESION]
    if group == ONE_LESION_SCAN:
        single = single[(single["scan_lesion_count"] == 1) & (single["n_whole_organ_prompts"] > 0)]
    else:
        single = single[single["scan_lesion_count"] > 1]
    if single.empty:
        return None
    rows = all_lesion_categories(_means(single, SCORE_KEY_COLUMNS), REFERENCE_COLUMNS, ("n",), (SINGLE_LESION,))
    return rows.rename(index={ALL: SCAN_LESIONS_CATEGORY}, level="category").rename(index={ALL: group}, level="wording")


def _with_benefit(table: pd.DataFrame) -> pd.DataFrame:
    return table.assign(
        benefit_dice=table["dice"] - table["dice_whole_organ_pred"],
        benefit_f1=table["f1"] - table["f1_whole_organ_pred"],
    )


def grounding_scores(units: pd.DataFrame) -> pd.DataFrame:
    """The grounded scores, their whole-organ reference and the benefit, indexed by (category, wording, organ): each
    category, `all` of them, and the single-lesion prompts by the number of lesions of their scan."""
    if units.empty:
        return pd.DataFrame(columns=[*REFERENCE_COLUMNS, "n", "benefit_dice", "benefit_f1"])
    by_organ = _means(units, SCORE_KEY_COLUMNS)
    pooled = _means(units, ["category", "wording"]).assign(organ=GLOBAL_ORGAN).set_index("organ", append=True)
    every = all_lesion_categories(by_organ, REFERENCE_COLUMNS, ("n",))
    by_scan_rows = [_by_scan(units, group) for group in (ONE_LESION_SCAN, SEVERAL_LESION_SCAN)]
    by_scan_rows = [rows for rows in by_scan_rows if rows is not None]
    return _with_benefit(pd.concat([by_organ, pooled, every, *by_scan_rows]))


def _rows_of(table: pd.DataFrame, category: str) -> pd.DataFrame:
    """The (category, `all`) rows by organ; none when the scored prompts hold no such category."""
    index = table.index
    chosen = (index.get_level_values("category") == category) & (index.get_level_values("wording") == ALL)
    return table[chosen].droplevel(["category", "wording"])


def summary(scores: pd.DataFrame, grounding: pd.DataFrame) -> pd.DataFrame:
    """The paper's summary rows per organ and over all of them (`global`): the whole organ, the grounded categories
    (`all`), every prompt (the mean of those two, weighted by their units), the grounded categories' whole-organ
    reference and the grounding benefit."""
    whole_organ = _rows_of(scores, WHOLE_ORGAN)[["dice", "f1", "n"]]
    grounded = _rows_of(scores, ALL)[["dice", "f1", "n"]]
    both = pd.concat([whole_organ, grounded])
    weighted = both[["dice", "f1"]].mul(both["n"], axis=0).groupby(level="organ").sum()
    every = weighted.div(both.groupby(level="organ")["n"].sum(), axis=0).join(both.groupby(level="organ")["n"].sum())
    rows = {SUMMARY_ROWS[0]: every, SUMMARY_ROWS[1]: whole_organ, SUMMARY_ROWS[2]: grounded}
    if not grounding.empty:
        totals = _rows_of(grounding, ALL)
        reference = totals[["dice_whole_organ_pred", "f1_whole_organ_pred", "n"]]
        rows[SUMMARY_ROWS[3]] = reference.rename(columns={"dice_whole_organ_pred": "dice", "f1_whole_organ_pred": "f1"})
        benefit = totals[["benefit_dice", "benefit_f1", "n"]]
        rows[SUMMARY_ROWS[4]] = benefit.rename(columns={"benefit_dice": "dice", "benefit_f1": "f1"})
    return pd.concat(rows, names=["row"])
