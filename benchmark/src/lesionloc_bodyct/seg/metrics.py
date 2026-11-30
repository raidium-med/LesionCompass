"""Lesion-level and voxel-level metrics of one prompt.

The voxel Dice says how well the mask is drawn; the lesion-level counts say whether each lesion asked for was found,
and whether the model invented others:

- **Predicted components** are the connected components (26-connectivity) of the predicted mask.
- **Ground-truth lesions** are re-derived from the prompt's mask, the union of its lesions: its connected components,
  held to the declared number of lesions, extra pieces joining the nearest of the largest ones (`merge_fragments`). A
  mask declared to hold one lesion is that lesion, whole.
- **Matching** is many-to-many: a lesion is *found* when the predicted components together cover at least 20 % of it,
  and a component is a *false positive* when less than 20 % of it lies on the prompt's lesions. A lesion predicted in
  two pieces is found, and neither piece is a false positive.
- **Lesion Dice**: a lesion against the union of the components touching it, less their voxels on the prompt's other
  lesions: merging two lesions asked for together is no error. A lesion no component touches has a Dice of 0.
"""

from dataclasses import dataclass, field

import cc3d
import numpy as np
import pandas as pd
from scipy import ndimage

Box = tuple[slice, slice, slice]


@dataclass(frozen=True)
class InstanceMetricsConfig:
    overlap_threshold: float = 0.2
    connectivity: int = 26


@dataclass
class PromptMetrics:
    """One prompt's figures, a row per ground-truth lesion and a row per (predicted component, lesion it overlaps)."""

    dice: float
    n_gt: int
    tp: int
    fn: int
    fp: int
    n_pred: int
    lesion_dice_mean: float | None
    n_touched: int
    lesion_rows_list: list[dict] = field(default_factory=list)
    component_rows_list: list[dict] = field(default_factory=list)

    @property
    def f1(self) -> float:
        """The harmonic mean of the share of lesions found and the share of components not false positives; 0 when
        nothing is predicted, or when both shares are."""
        recall = self.tp / self.n_gt if self.n_gt else 0.0
        precision = (self.n_pred - self.fp) / self.n_pred if self.n_pred else 0.0
        return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def bounding_box(mask: np.ndarray) -> Box | None:
    """The smallest box holding every non-zero voxel, None for an empty mask."""
    box = []
    for axis in range(mask.ndim):
        nonzero = np.flatnonzero(np.any(mask, axis=tuple(a for a in range(mask.ndim) if a != axis)))
        if nonzero.size == 0:
            return None
        box.append(slice(int(nonzero[0]), int(nonzero[-1]) + 1))
    return tuple(box)


def union_box(first: Box, second: Box | None) -> Box:
    if second is None:
        return first
    return tuple(slice(min(a.start, b.start), max(a.stop, b.stop)) for a, b in zip(first, second))


def paste(crop: np.ndarray, crop_box: Box, box: Box) -> np.ndarray:
    """``crop``, which covers ``crop_box``, on the grid of ``box``: zeros where it does not reach."""
    out = np.zeros(tuple(s.stop - s.start for s in box), dtype=crop.dtype)
    overlap = tuple(slice(max(a.start, b.start), min(a.stop, b.stop)) for a, b in zip(crop_box, box))
    if any(s.start >= s.stop for s in overlap):
        return out
    out[tuple(slice(s.start - b.start, s.stop - b.start) for s, b in zip(overlap, box))] = crop[
        tuple(slice(s.start - c.start, s.stop - c.start) for s, c in zip(overlap, crop_box))
    ]
    return out


def voxel_dice(gt: np.ndarray, pred: np.ndarray) -> float:
    """``2|P∩G| / (|P|+|G|)``; NaN when both are empty."""
    total = int(gt.sum()) + int(pred.sum())
    return float(2 * np.logical_and(gt, pred).sum() / total) if total else float("nan")


def derive_gt_instances(binary_mask: np.ndarray, connectivity: int = 26) -> np.ndarray:
    """A binary mask split into an integer map of its connected components."""
    binary_mask = np.asarray(binary_mask).astype(bool)
    if not binary_mask.any():
        return np.zeros(binary_mask.shape, dtype=np.uint16)
    return cc3d.connected_components(binary_mask, connectivity=connectivity).astype(np.uint16)


def merge_fragments(instances: np.ndarray, n_declared: int, spacing: tuple[float, float, float]) -> np.ndarray:
    """Keep the ``n_declared`` largest instances and give every other one to the nearest of them.

    Splitting an annotation cuts specks of a few voxels off it, and each would count as a missed lesion. The declared
    count says how many are real, and the largest are taken to be those. Fewer pieces than declared means lesions that
    touch, which nothing here can split.
    """
    ids, counts = np.unique(instances[instances > 0], return_counts=True)
    if len(ids) <= n_declared:
        return instances
    kept_ids = ids[np.argsort(-counts, kind="stable")[:n_declared]]
    box = bounding_box(instances)
    crop = instances[box]
    kept = np.isin(crop, kept_ids)
    nearest_kept = ndimage.distance_transform_edt(~kept, sampling=spacing, return_distances=False, return_indices=True)
    merged = instances.copy()
    merged[box] = np.where((crop > 0) & ~kept, crop[tuple(nearest_kept)], crop)
    return merged


def gt_instances(
    binary_mask: np.ndarray, spacing: tuple[float, float, float], n_declared: int, connectivity: int = 26
) -> np.ndarray:
    """The lesions of a mask, held to the declared count."""
    if n_declared == 1:
        return np.asarray(binary_mask).astype(bool).astype(np.uint16)
    return merge_fragments(derive_gt_instances(binary_mask, connectivity), n_declared, spacing)


def _lesion_ids(gt_array: np.ndarray, scan_lesions: np.ndarray) -> dict[int, int]:
    """Each lesion's id in the scan's labelling: the scan lesion it overlaps most."""
    inside = gt_array > 0
    pairs, counts = np.unique(np.stack((gt_array[inside], scan_lesions[inside]), axis=1), axis=0, return_counts=True)
    gt_idx_to_count: dict[int, int] = {}
    gt_idx_to_lesion_id: dict[int, int] = {}
    for (gt_idx, lesion_id), count in zip(pairs.tolist(), counts.tolist()):
        if lesion_id > 0 and count > gt_idx_to_count.get(gt_idx, 0):
            gt_idx_to_count[gt_idx] = count
            gt_idx_to_lesion_id[gt_idx] = lesion_id
    return gt_idx_to_lesion_id


def _overlaps(gt_array: np.ndarray, pred_array: np.ndarray, voxel_volume_mm3: float) -> pd.DataFrame:
    """One row per overlapping (lesion, component) pair, with the volume they share."""
    columns_list = ["pred_idx", "gt_idx", "overlap_mm3"]
    overlap_mask = (gt_array > 0) & (pred_array > 0)
    if not np.any(overlap_mask):
        return pd.DataFrame({"pred_idx": [], "gt_idx": [], "overlap_mm3": []}).astype({"pred_idx": int, "gt_idx": int})
    pairs, counts = np.unique(
        np.stack((gt_array[overlap_mask], pred_array[overlap_mask]), axis=1), axis=0, return_counts=True
    )
    rows_list = [
        {"pred_idx": int(pred_idx), "gt_idx": int(gt_idx), "overlap_mm3": count * voxel_volume_mm3}
        for (gt_idx, pred_idx), count in zip(pairs, counts)
    ]
    return pd.DataFrame(rows_list, columns=columns_list)


def _component_table(pred_idx_to_volume: dict[int, float], df_mm: pd.DataFrame) -> pd.DataFrame:
    """Each predicted component's volume and the share of it on the prompt's lesions."""
    components = pd.DataFrame(
        {"pred_idx": list(pred_idx_to_volume), "volume_mm3": list(pred_idx_to_volume.values())}
    ).astype({"pred_idx": int, "volume_mm3": float})
    if df_mm.empty:
        return components.assign(lesion_share=0.0)
    on_lesions = df_mm.groupby("pred_idx")["overlap_mm3"].sum()
    return components.assign(lesion_share=components["pred_idx"].map(on_lesions).fillna(0.0) / components["volume_mm3"])


def _match_per_gt(
    gt_idx_to_volume: dict[int, float], pred_idx_to_volume: dict[int, float], df_mm: pd.DataFrame, threshold: float
) -> tuple[dict[int, bool], dict[int, float]]:
    """Per lesion, whether it was found and its Dice against the components touching it (absent when untouched)."""
    if df_mm.empty:
        return {idx: False for idx in gt_idx_to_volume}, {}
    gt_volume = pd.Series(gt_idx_to_volume, dtype=float)
    pred_volume = pd.Series(pred_idx_to_volume, dtype=float)
    gt_ratio = df_mm.groupby("gt_idx")["overlap_mm3"].sum().reindex(gt_volume.index, fill_value=0.0) / gt_volume
    pred_on_gt = df_mm.groupby("pred_idx")["overlap_mm3"].sum()
    per_gt = (
        df_mm.assign(
            pred_volume=df_mm["pred_idx"].map(pred_volume),
            pred_on_other_gt=df_mm["pred_idx"].map(pred_on_gt) - df_mm["overlap_mm3"],
        )
        .groupby("gt_idx")[["overlap_mm3", "pred_volume", "pred_on_other_gt"]]
        .sum()
    )
    dice = (
        2
        * per_gt["overlap_mm3"]
        / (gt_volume.reindex(per_gt.index) + per_gt["pred_volume"] - per_gt["pred_on_other_gt"])
    )
    gt_idx_to_dice = {int(idx): float(value) for idx, value in dice.items()}
    gt_idx_to_matched = {int(idx): bool(value >= threshold) for idx, value in gt_ratio.items()}
    return gt_idx_to_matched, gt_idx_to_dice


def _volumes(label_array: np.ndarray, voxel_volume_mm3: float) -> dict[int, float]:
    return {
        int(idx): float(count) * voxel_volume_mm3
        for idx, count in zip(*np.unique(label_array[label_array > 0], return_counts=True))
    }


def prompt_metrics(
    gt: np.ndarray,
    pred: np.ndarray,
    spacing: tuple[float, float, float],
    n_declared: int,
    scan_lesions: np.ndarray | None = None,
    config: InstanceMetricsConfig = InstanceMetricsConfig(),
) -> PromptMetrics:
    """The metrics of one prompt, from its ground-truth and predicted masks on the same grid (a crop of the scan holding
    every voxel of both is enough). ``scan_lesions``, on that grid too, labels every lesion of the scan once, so that
    the lesion rows name a lesion the same under every prompt."""
    voxel_volume_mm3 = float(np.prod(spacing))
    gt = np.ascontiguousarray(gt, dtype=bool)
    pred = np.ascontiguousarray(pred, dtype=bool)
    pred_array = (
        cc3d.connected_components(pred, connectivity=26).astype(np.uint16)
        if pred.any()
        else np.zeros(pred.shape, np.uint16)
    )
    pred_idx_to_volume = _volumes(pred_array, voxel_volume_mm3)
    gt_array = gt_instances(gt, spacing, n_declared, config.connectivity)
    gt_idx_to_volume = _volumes(gt_array, voxel_volume_mm3)

    df_mm = _overlaps(gt_array, pred_array, voxel_volume_mm3)
    components = _component_table(pred_idx_to_volume, df_mm)
    gt_idx_to_matched, gt_idx_to_dice = _match_per_gt(
        gt_idx_to_volume, pred_idx_to_volume, df_mm, config.overlap_threshold
    )
    tp = sum(gt_idx_to_matched.values())
    metrics = PromptMetrics(
        dice=voxel_dice(gt, pred),
        n_gt=len(gt_idx_to_volume),
        tp=tp,
        fn=len(gt_idx_to_volume) - tp,
        fp=int((components["lesion_share"] < config.overlap_threshold).sum()),
        n_pred=len(pred_idx_to_volume),
        lesion_dice_mean=float(np.mean(list(gt_idx_to_dice.values()))) if gt_idx_to_dice else None,
        n_touched=len(gt_idx_to_dice),
    )
    gt_idx_to_lesion_id = _lesion_ids(gt_array, scan_lesions) if scan_lesions is not None else {}
    metrics.lesion_rows_list = [
        {
            "gt_idx": idx,
            "lesion_id": gt_idx_to_lesion_id.get(idx),
            "volume_mm3": volume_mm3,
            "matched": gt_idx_to_matched.get(idx, False),
            "dice": gt_idx_to_dice.get(idx, 0.0),
        }
        for idx, volume_mm3 in gt_idx_to_volume.items()
    ]
    pairs = components.merge(df_mm[["pred_idx", "gt_idx", "overlap_mm3"]], on="pred_idx", how="left")
    metrics.component_rows_list = [
        {
            "pred_idx": int(row.pred_idx),
            "volume_mm3": float(row.volume_mm3),
            "lesion_share": float(row.lesion_share),
            "false_positive": bool(row.lesion_share < config.overlap_threshold),
            "gt_idx": None if pd.isna(row.gt_idx) else int(row.gt_idx),
            "overlap_mm3": 0.0 if pd.isna(row.overlap_mm3) else float(row.overlap_mm3),
        }
        for row in pairs.itertuples()
    ]
    return metrics
