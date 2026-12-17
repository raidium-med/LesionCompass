"""The scores of a submission: one row per prompt category, wording and organ.

- **Units.** Scores are means over units, not prompts, so that a target named by many paraphrases weighs no more than
  one named once. Whole organ: one unit per scan and organ, the mean of its whole-organ prompts (their wordings folded
  into `all`). Single and multiple lesions: one unit per target (the lesions a prompt designates in a scan, its
  `group_key`) and wording, the mean of the prompts naming it.
- **Scores** are means over the units of a category in an organ; in `global`, over the units of every organ pooled.
- **All categories** (`all`, `all`) is, per organ, the mean of its lesion categories (single and multiple lesions, by
  wording), each counting once, and in `global` the mean over the organs weighted by their units.

Per prompt: `dice` is the voxel Dice; `dice_if_found` the mean Dice of its lesions that were found (undefined, and left
out of the means, when none was), a lesion's Dice being the prompt's voxel Dice under a single-lesion prompt; `recall`
the share of its lesions found; `precision` the share of its predicted components on them, 0 when nothing is
predicted; `f1` their harmonic mean, 0 when both are; `fp` the predicted components off its lesions. A row holds their
means, so its `f1` is not the harmonic mean of its `precision` and `recall`.
"""

import numpy as np
import pandas as pd

from lesioncompass.benchmark.seg.prompts import MULTIPLE_LESIONS, SINGLE_LESION, WHOLE_ORGAN

METRICS = ("dice", "f1", "dice_if_found", "recall", "precision", "fp")
ALL = "all"
GLOBAL_ORGAN = "global"
PROMPT_KEY_COLUMNS = ("dataset", "scan_id", "prompt_id")
SCAN_KEY_COLUMNS = ("dataset", "scan_id")
TARGET_KEY_COLUMNS = (*SCAN_KEY_COLUMNS, "organ", "category", "wording", "group_key")
SCORE_KEY_COLUMNS = ["category", "wording", "organ"]
LESION_CATEGORIES = (SINGLE_LESION, MULTIPLE_LESIONS)


def target_wording(prompts: pd.DataFrame) -> pd.Series:
    """The wording a prompt's target is counted under: its own, whole-organ wordings being folded into one."""
    return prompts["wording"].where(prompts["category"] != WHOLE_ORGAN, ALL)


def lesion_pairs(
    prompts: pd.DataFrame, lesions: pd.DataFrame, category_list: tuple[str, ...] = LESION_CATEGORIES
) -> pd.DataFrame:
    """One row per (prompt, lesion): a single-lesion prompt's lesion takes the prompt's voxel Dice, so that segmenting
    the neighbours of the lesion asked for costs; another prompt's lesion its own Dice."""
    scored = prompts[prompts["category"].isin(category_list)].dropna(subset=["dice"])
    pairs = lesions[[*PROMPT_KEY_COLUMNS, "gt_idx", "lesion_id", "matched", "dice"]].merge(
        scored[[*PROMPT_KEY_COLUMNS, "organ", "category", "wording", "dice", "n_pred", "fp"]].rename(
            columns={"dice": "prompt_dice"}
        ),
        on=list(PROMPT_KEY_COLUMNS),
    )
    pairs["dice"] = pairs["prompt_dice"].where(pairs["category"] == SINGLE_LESION, pairs["dice"])
    pairs["matched"] = pairs["matched"].astype(bool)
    missing = pairs["lesion_id"].isna()
    if missing.any():
        pairs.loc[missing, "lesion_id"] = -np.arange(1, int(missing.sum()) + 1)
    return pairs.drop(columns="prompt_dice")


def prompt_scores(prompts: pd.DataFrame, lesions: pd.DataFrame) -> pd.DataFrame:
    """The prompts with their recall, precision, F1 and Dice if found."""
    scored = prompts.dropna(subset=["dice", "tp"])
    recall = scored["tp"] / (scored["tp"] + scored["fn"])
    precision = ((scored["n_pred"] - scored["fp"]) / scored["n_pred"]).where(scored["n_pred"] > 0, 0.0)
    f1 = (2 * precision * recall / (precision + recall)).fillna(0.0)
    pairs = lesion_pairs(scored, lesions, category_list=(WHOLE_ORGAN, *LESION_CATEGORIES))
    found_dice = pairs["dice"].where(pairs["matched"]).groupby([pairs[key] for key in PROMPT_KEY_COLUMNS]).mean()
    scored = scored.assign(recall=recall, precision=precision, f1=f1)
    return scored.join(found_dice.rename("dice_if_found"), on=list(PROMPT_KEY_COLUMNS))


def units(prompts: pd.DataFrame, lesions: pd.DataFrame) -> pd.DataFrame:
    scored = prompt_scores(prompts, lesions)
    scored = scored.assign(wording=target_wording(scored))
    whole_organ = scored[scored["category"] == WHOLE_ORGAN]
    lesion_prompts = scored[scored["category"].isin(LESION_CATEGORIES)]
    return pd.concat(
        [
            whole_organ.groupby([*SCAN_KEY_COLUMNS, "organ", "category", "wording"])[list(METRICS)]
            .mean()
            .reset_index(),
            lesion_prompts.groupby(list(TARGET_KEY_COLUMNS), dropna=False)[list(METRICS)].mean().reset_index(),
        ]
    )


def _mean_scores(unit_rows: pd.DataFrame, key_list: list[str]) -> pd.DataFrame:
    grouped = unit_rows.groupby(key_list)
    counts = pd.concat([grouped.size().rename("n"), grouped["dice_if_found"].count().rename("n_found")], axis=1)
    return grouped[list(METRICS)].mean().join(counts)


def all_lesion_categories(
    scores: pd.DataFrame,
    metric_list: tuple[str, ...] | list[str],
    count_list: tuple[str, ...] | list[str],
    category_list: tuple[str, ...] = LESION_CATEGORIES,
) -> pd.DataFrame:
    """The `all` category: per organ the mean of the rows of ``category_list`` (each category and wording counting
    once) and the sum of their counts, and in `global` the mean over the organs weighted by their `n`."""
    lesion_scores = scores[scores.index.get_level_values("category").isin(category_list)]
    by_organ = lesion_scores.groupby("organ")
    per_organ = by_organ[list(metric_list)].mean().join(by_organ[list(count_list)].sum())
    if per_organ.empty:
        return lesion_scores
    weights = per_organ[list(metric_list)].notna().mul(per_organ["n"], axis=0)
    overall = per_organ[list(metric_list)].fillna(0).mul(per_organ["n"], axis=0).sum() / weights.sum()
    totals = per_organ[list(count_list)].sum().to_dict()
    rows = pd.concat([per_organ, overall.to_frame(GLOBAL_ORGAN).T.assign(**totals)])
    rows.index = pd.MultiIndex.from_arrays([[ALL] * len(rows), [ALL] * len(rows), rows.index], names=SCORE_KEY_COLUMNS)
    return rows


def scores_of_units(unit_rows: pd.DataFrame) -> pd.DataFrame:
    by_organ = _mean_scores(unit_rows, SCORE_KEY_COLUMNS)
    pooled = _mean_scores(unit_rows, ["category", "wording"]).assign(organ=GLOBAL_ORGAN).set_index("organ", append=True)
    return pd.concat([by_organ, pooled, all_lesion_categories(by_organ, METRICS, ("n", "n_found"))])


def model_scores(prompts: pd.DataFrame, lesions: pd.DataFrame) -> pd.DataFrame:
    """The scores indexed by (category, wording, organ), the whole organ and `all` categories included."""
    return scores_of_units(units(prompts, lesions))
