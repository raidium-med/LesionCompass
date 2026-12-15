"""The scores of the lesions of each size, each size scored apart even where one prompt names lesions of several.

A lesion's size is the diameter of the sphere of its volume. For one prompt and one size, recall is the share of its
lesions of that size found, and precision the share of the components attributed to that size that are not false
positives (0 when there is none). A component is attributed to the lesions it overlaps, split in proportion to its
overlap with each, and to its own size when it touches none. The figures are then averaged as the scores are: over the
paraphrases of a target, then over the targets of a category and organ. The Dice of a size is the mean Dice of its
lesions, each counting once per target; a lesion no component touches counts with a Dice of 0. The figures of `all`
sizes are those of `scores.model_scores`.
"""

import math

import pandas as pd

from lesioncompass.benchmark.seg.prompts import WHOLE_ORGAN
from lesioncompass.benchmark.seg.scores import (
    ALL,
    GLOBAL_ORGAN,
    LESION_CATEGORIES,
    PROMPT_KEY_COLUMNS,
    SCORE_KEY_COLUMNS,
    TARGET_KEY_COLUMNS,
    all_lesion_categories,
    lesion_pairs,
    target_wording,
)

SIZE_COLUMN = "size"
SIZE_EDGES_MM = (0.0, 8.0, 16.0, math.inf)
SIZE_LABELS = ("<8 mm", "8-16 mm", ">=16 mm")
SIZE_KEY_COLUMNS = [*SCORE_KEY_COLUMNS, SIZE_COLUMN]
RATE_COLUMNS = ["dice", "f1", "recall", "precision"]
COUNT_COLUMNS = ["n", "lesions"]
_PROMPT_SIZE_KEY = [*PROMPT_KEY_COLUMNS, SIZE_COLUMN]


def size_bins(volume_mm3: pd.Series) -> pd.Series:
    diameter_mm = (6.0 * volume_mm3 / math.pi) ** (1 / 3)
    return pd.cut(diameter_mm, list(SIZE_EDGES_MM), labels=list(SIZE_LABELS), right=False).astype(object)


def _prompt_to_target(prompts: pd.DataFrame) -> pd.DataFrame:
    group_key = prompts["group_key"].where(prompts["category"] != WHOLE_ORGAN, "").fillna("").astype(str)
    targets = prompts.assign(wording=target_wording(prompts), group_key=group_key)
    return targets[[*PROMPT_KEY_COLUMNS, *TARGET_KEY_COLUMNS[2:]]].drop_duplicates(list(PROMPT_KEY_COLUMNS))


def _sized_lesions(lesions: pd.DataFrame, prompt_to_target: pd.DataFrame) -> pd.DataFrame:
    """The lesions of the scored prompts with their size, the median volume over the paraphrases of their target."""
    rows = lesions[[*PROMPT_KEY_COLUMNS, "gt_idx", "volume_mm3", "matched"]]
    rows = rows.drop_duplicates([*PROMPT_KEY_COLUMNS, "gt_idx"]).merge(prompt_to_target, on=list(PROMPT_KEY_COLUMNS))
    median_mm3 = rows.groupby([*TARGET_KEY_COLUMNS, "gt_idx"])["volume_mm3"].transform("median")
    return rows.assign(**{SIZE_COLUMN: size_bins(median_mm3), "found": rows["matched"].astype(float)})


def prompt_size_counts(prompts: pd.DataFrame, lesions: pd.DataFrame, components: pd.DataFrame) -> pd.DataFrame:
    """Per prompt and size: its lesions (`n`), found (`tp`) and missed (`fn`), and the components attributed to the size
    (`n_pred`), with those of them that are false positives (`fp`)."""
    prompts = prompts.dropna(subset=["dice", "tp"])
    prompt_to_target = _prompt_to_target(prompts)
    lesion_rows = _sized_lesions(lesions, prompt_to_target)
    lesion_counts = lesion_rows.groupby(_PROMPT_SIZE_KEY).agg(n=("found", "size"), tp=("found", "sum"))
    lesion_counts["fn"] = lesion_counts["n"] - lesion_counts["tp"]

    rows = components[[*PROMPT_KEY_COLUMNS, "pred_idx", "volume_mm3", "false_positive", "gt_idx", "overlap_mm3"]]
    rows = rows.astype({"volume_mm3": float, "overlap_mm3": float, "false_positive": float, "gt_idx": float})
    lesion_sizes = lesion_rows[[*PROMPT_KEY_COLUMNS, "gt_idx", SIZE_COLUMN]]
    rows = rows.merge(prompt_to_target[list(PROMPT_KEY_COLUMNS)], on=list(PROMPT_KEY_COLUMNS)).merge(
        lesion_sizes.rename(columns={SIZE_COLUMN: "lesion_size"}), on=[*PROMPT_KEY_COLUMNS, "gt_idx"], how="left"
    )
    overlap = rows.groupby([*PROMPT_KEY_COLUMNS, "pred_idx"])["overlap_mm3"].transform("sum")
    weight = (rows["overlap_mm3"] / overlap).where(overlap > 0, 1.0)
    size = rows["lesion_size"].where(rows["lesion_size"].notna(), size_bins(rows["volume_mm3"]))
    component_counts = (
        rows.assign(**{SIZE_COLUMN: size, "n_pred": weight, "fp": weight * rows["false_positive"]})
        .groupby(_PROMPT_SIZE_KEY)[["n_pred", "fp"]]
        .sum()
    )
    counts = lesion_counts.join(component_counts, how="outer").fillna(0.0)
    return counts[["n", "tp", "fn", "n_pred", "fp"]]


def size_units(prompts: pd.DataFrame, lesions: pd.DataFrame, components: pd.DataFrame) -> pd.DataFrame:
    """Per target and size it has a lesion of: its lesions of the size, the recall, precision and F1 of its prompts on
    them averaged over its paraphrases, and the sum of the Dice of those lesions."""
    prompts = prompts.dropna(subset=["dice", "tp"])
    prompt_to_target = _prompt_to_target(prompts)
    counts = prompt_size_counts(prompts, lesions, components).reset_index()
    counts = counts[counts["n"] > 0]
    recall = counts["tp"] / counts["n"]
    precision = ((counts["n_pred"] - counts["fp"]) / counts["n_pred"]).where(counts["n_pred"] > 0, 0.0)
    f1 = (2 * precision * recall / (precision + recall)).fillna(0.0)
    per_prompt = counts.assign(recall=recall, precision=precision, f1=f1).merge(
        prompt_to_target, on=list(PROMPT_KEY_COLUMNS)
    )
    key_list = [*TARGET_KEY_COLUMNS, SIZE_COLUMN]
    rates = per_prompt.groupby(key_list)[["f1", "recall", "precision"]].mean()

    pairs = lesion_pairs(prompts, lesions, category_list=(WHOLE_ORGAN, *LESION_CATEGORIES))
    pairs = pairs[[*PROMPT_KEY_COLUMNS, "gt_idx", "dice"]]
    sized = _sized_lesions(lesions, prompt_to_target)[[*PROMPT_KEY_COLUMNS, "gt_idx", SIZE_COLUMN]]
    pairs = pairs.merge(sized, on=[*PROMPT_KEY_COLUMNS, "gt_idx"]).merge(prompt_to_target, on=list(PROMPT_KEY_COLUMNS))
    per_lesion = pairs.groupby([*key_list, "gt_idx"])["dice"].mean().reset_index()
    lesion_dice = per_lesion.groupby(key_list)["dice"].agg(lesions="size", dice_sum="sum")
    return rates.join(lesion_dice).reset_index()


def _strata(unit_rows: pd.DataFrame, key_list: list[str]) -> pd.DataFrame:
    grouped = unit_rows.groupby(key_list)
    out = grouped[["f1", "recall", "precision"]].mean().join(grouped.size().rename("n"))
    out = out.join(grouped["lesions"].sum())
    return out.assign(dice=grouped["dice_sum"].sum() / out["lesions"])[[*RATE_COLUMNS, *COUNT_COLUMNS]]


def size_scores(unit_rows: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """The scores per (category, wording, organ, size), for each size and for `all` of them; ``scores`` is
    `scores.model_scores`, whose recall, precision, F1 and units are those of `all` sizes."""
    unit_rows = pd.concat([unit_rows, unit_rows.assign(**{SIZE_COLUMN: ALL})])
    by_organ = _strata(unit_rows, SIZE_KEY_COLUMNS)
    pooled = _strata(unit_rows, ["category", "wording", SIZE_COLUMN])
    pooled = pooled.assign(organ=GLOBAL_ORGAN).set_index("organ", append=True).reorder_levels(SIZE_KEY_COLUMNS)
    all_categories = pd.concat(
        {
            size: all_lesion_categories(rows.droplevel(SIZE_COLUMN), RATE_COLUMNS, COUNT_COLUMNS)
            for size, rows in by_organ.groupby(level=SIZE_COLUMN)
        },
        names=[SIZE_COLUMN],
    ).reorder_levels(SIZE_KEY_COLUMNS)
    sized = pd.concat([by_organ, pooled, all_categories])
    everything = sized.xs(ALL, level=SIZE_COLUMN)[["dice", "lesions"]]
    everything = scores[["n", "f1", "recall", "precision"]].join(everything).fillna({"lesions": 0.0})
    everything = everything.assign(**{SIZE_COLUMN: ALL}).set_index(SIZE_COLUMN, append=True)
    return pd.concat([sized[sized.index.get_level_values(SIZE_COLUMN) != ALL], everything[sized.columns]])
