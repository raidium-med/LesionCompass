import numpy as np
import pytest

from lesionloc_bodyct.seg.metrics import (
    bounding_box,
    merge_fragments,
    paste,
    prompt_metrics,
    voxel_dice,
)

SHAPE = (40, 40, 40)
SPACING = (1.0, 1.0, 1.0)


def _blocks(*corners: tuple[int, int, int], size: int = 4) -> np.ndarray:
    mask = np.zeros(SHAPE, dtype=bool)
    for x, y, z in corners:
        mask[x : x + size, y : y + size, z : z + size] = True
    return mask


def _lesion_dice_list(gt: np.ndarray, pred: np.ndarray, n_declared: int) -> list[float]:
    rows_list = prompt_metrics(gt, pred, SPACING, n_declared).lesion_rows_list
    return [row["dice"] for row in sorted(rows_list, key=lambda row: row["gt_idx"])]


def test_perfect_prediction():
    gt = _blocks((5, 5, 5), (20, 20, 20), (30, 30, 30))
    metrics = prompt_metrics(gt, gt, SPACING, 3)
    assert (metrics.tp, metrics.fn, metrics.fp, metrics.n_pred) == (3, 0, 0, 3)
    assert metrics.dice == 1.0
    assert metrics.lesion_dice_mean == pytest.approx(1.0)


def test_one_missed_lesion_and_one_spurious_prediction():
    gt = _blocks((5, 5, 5), (20, 20, 20), (30, 30, 30))
    metrics = prompt_metrics(gt, _blocks((5, 5, 5), (20, 20, 20), (12, 12, 12)), SPACING, 3)
    assert (metrics.tp, metrics.fn, metrics.fp, metrics.n_pred) == (2, 1, 1, 3)


def test_no_prediction_makes_every_lesion_a_false_negative():
    metrics = prompt_metrics(_blocks((5, 5, 5), (20, 20, 20)), np.zeros(SHAPE, bool), SPACING, 2)
    assert (metrics.tp, metrics.fn, metrics.fp, metrics.n_pred, metrics.dice) == (0, 2, 0, 0, 0.0)
    assert metrics.component_rows_list == []


def test_one_prediction_spanning_two_lesions_matches_both():
    gt = np.zeros(SHAPE, dtype=bool)
    gt[5:9, 5:9, 5:9] = gt[12:16, 5:9, 5:9] = True
    pred = np.zeros(SHAPE, dtype=bool)
    pred[5:16, 5:9, 5:9] = True
    metrics = prompt_metrics(gt, pred, SPACING, 2)
    assert (metrics.tp, metrics.fn, metrics.fp) == (2, 0, 0)


def test_fewer_pieces_than_declared_lesions_shows_in_the_derived_count():
    gt = _blocks((5, 5, 5), (20, 20, 20), (30, 30, 30))
    assert prompt_metrics(gt, gt, SPACING, 4).n_gt == 3


def test_pieces_beyond_the_declared_count_join_the_nearest_lesion():
    gt = _blocks((5, 5, 5), (25, 25, 25))
    gt[11, 6, 6] = gt[12, 6, 6] = True
    gt[31, 26, 26] = True
    gt[5, 5, 20] = True
    metrics = prompt_metrics(gt, _blocks((5, 5, 5), (25, 25, 25)), SPACING, 2)
    assert (metrics.n_gt, metrics.tp, metrics.fn) == (2, 2, 0)
    assert sorted(row["volume_mm3"] for row in metrics.lesion_rows_list) == [65.0, 67.0]


def test_merge_fragments_keeps_the_largest_pieces_as_lesions():
    instances = np.zeros(SHAPE, dtype=np.uint16)
    instances[5:9, 5:9, 5:9] = 1
    instances[20:22, 20:22, 20:22] = 2
    instances[30, 30, 30] = 3
    merged = merge_fragments(instances, n_declared=2, spacing=SPACING)
    assert set(np.unique(merged[merged > 0])) == {1, 2}
    assert merged[30, 30, 30] == 2
    assert merge_fragments(instances, n_declared=3, spacing=SPACING) is instances


def test_an_untouched_lesion_scores_a_dice_of_zero():
    rows_list = prompt_metrics(_blocks((5, 5, 5), (30, 30, 30)), _blocks((5, 5, 5)), SPACING, 2).lesion_rows_list
    assert sorted((row["matched"], row["dice"]) for row in rows_list) == [(False, 0.0), (True, pytest.approx(1.0))]


def test_a_lesion_predicted_in_two_pieces_is_scored_on_both():
    gt = np.zeros(SHAPE, dtype=bool)
    gt[5:13, 5:9, 5:9] = True
    pred = np.zeros(SHAPE, dtype=bool)
    pred[5:9, 5:9, 5:9] = pred[10:13, 5:9, 5:9] = True
    assert _lesion_dice_list(gt, pred, 1) == [pytest.approx(2 * 112 / (128 + 112))]


def test_merging_two_lesions_the_prompt_asked_for_costs_no_dice():
    gt = np.zeros(SHAPE, dtype=bool)
    gt[5:9, 5:9, 5:9] = gt[11:15, 5:9, 5:9] = True
    pred = np.zeros(SHAPE, dtype=bool)
    pred[5:15, 5:9, 5:9] = True
    assert _lesion_dice_list(gt, pred, 2) == [pytest.approx(2 * 64 / (64 + 64 + 32))] * 2


def test_a_prediction_spilling_onto_the_background_still_costs_dice():
    gt = _blocks((5, 5, 5))
    pred = gt.copy()
    pred[9:13, 5:9, 5:9] = True
    assert _lesion_dice_list(gt, pred, 1) == [pytest.approx(2 * 64 / (64 + 128))]


def test_a_single_declared_lesion_is_never_split():
    gt = _blocks((5, 5, 5))
    gt[30, 30, 30] = True
    pred = _blocks((5, 5, 5))
    rederived = prompt_metrics(gt, pred, SPACING, 2)
    declared = prompt_metrics(gt, pred, SPACING, 1)
    assert (rederived.n_gt, rederived.fn) == (2, 1)
    assert (declared.n_gt, declared.tp, declared.fn) == (1, 1, 0)


def test_one_lesion_keeps_one_id_under_every_prompt_naming_it():
    scan_lesions = np.zeros(SHAPE, dtype=np.uint16)
    scan_lesions[5:9, 5:9, 5:9] = 7
    scan_lesions[20:23, 20:23, 20:23] = 9
    lung = scan_lesions > 0
    lobe = scan_lesions == 9
    ids_lung = {r["lesion_id"] for r in prompt_metrics(lung, lung, SPACING, 2, scan_lesions).lesion_rows_list}
    ids_lobe = {r["lesion_id"] for r in prompt_metrics(lobe, lobe, SPACING, 1, scan_lesions).lesion_rows_list}
    assert ids_lung == {7, 9} and ids_lobe == {9}
    assert prompt_metrics(lobe, lobe, SPACING, 1).lesion_rows_list[0]["lesion_id"] is None


def test_an_oversized_prediction_is_a_false_positive_that_names_the_lesion_it_covers():
    metrics = prompt_metrics(_blocks((10, 10, 10), size=3), _blocks((5, 5, 5), size=12), SPACING, 1)
    assert (metrics.tp, metrics.fp) == (1, 1)
    (component,) = metrics.component_rows_list
    assert component["false_positive"] and component["volume_mm3"] == 1728.0
    assert component["lesion_share"] == pytest.approx(27 / 1728)
    assert (component["gt_idx"], component["overlap_mm3"]) == (metrics.lesion_rows_list[0]["gt_idx"], 27.0)


def test_an_undersized_prediction_is_a_correct_component_on_a_lesion_it_does_not_find():
    metrics = prompt_metrics(_blocks((10, 10, 10), size=12), _blocks((12, 12, 12), size=3), SPACING, 1)
    assert (metrics.tp, metrics.fn, metrics.fp) == (0, 1, 0)
    (component,) = metrics.component_rows_list
    assert not component["false_positive"] and component["lesion_share"] == 1.0


def test_a_component_over_two_lesions_has_a_row_for_each_with_its_overlap():
    gt = _blocks((5, 5, 5))
    gt[12:20, 5:9, 5:9] = True
    pred = np.zeros(SHAPE, dtype=bool)
    pred[5:20, 5:9, 5:9] = True
    metrics = prompt_metrics(gt, pred, SPACING, 2)
    volume_to_gt_idx = {row["volume_mm3"]: row["gt_idx"] for row in metrics.lesion_rows_list}
    rows_list = metrics.component_rows_list
    assert {row["gt_idx"]: row["overlap_mm3"] for row in rows_list} == {
        volume_to_gt_idx[64.0]: 64.0,
        volume_to_gt_idx[128.0]: 128.0,
    }
    assert metrics.fp == 0 and {row["volume_mm3"] for row in rows_list} == {240.0}


def test_a_prediction_off_the_ground_truth_gives_components_without_a_lesion():
    metrics = prompt_metrics(_blocks((5, 5, 5)), _blocks((25, 25, 25)), SPACING, 1)
    assert metrics.fp == 1
    assert [(row["false_positive"], row["gt_idx"]) for row in metrics.component_rows_list] == [(True, None)]


def test_spacing_scales_volumes():
    metrics = prompt_metrics(_blocks((5, 5, 5)), _blocks((5, 5, 5)), (0.5, 0.5, 2.0), 1)
    assert metrics.lesion_rows_list[0]["volume_mm3"] == pytest.approx(32.0)


def test_cropping_to_the_voxels_of_both_masks_changes_nothing():
    gt = _blocks((5, 5, 5), (25, 25, 25))
    gt[11, 6, 6] = True
    pred = _blocks((6, 5, 5), (20, 30, 30))
    box = bounding_box(gt | pred)
    full = prompt_metrics(gt, pred, SPACING, 2)
    cropped = prompt_metrics(gt[box], pred[box], SPACING, 2)
    assert (full.dice, full.tp, full.fp, full.fn, full.n_pred) == (
        cropped.dice,
        cropped.tp,
        cropped.fp,
        cropped.fn,
        cropped.n_pred,
    )
    assert full.lesion_rows_list == cropped.lesion_rows_list
    assert full.component_rows_list == cropped.component_rows_list


def test_paste_and_dice():
    crop = np.ones((2, 2, 2), dtype=bool)
    out = paste(crop, (slice(1, 3), slice(1, 3), slice(1, 3)), (slice(0, 4), slice(2, 4), slice(0, 4)))
    assert out.shape == (4, 2, 4) and out.sum() == 4
    assert voxel_dice(np.zeros(SHAPE, bool), np.zeros(SHAPE, bool)) != voxel_dice(
        _blocks((1, 1, 1)), _blocks((1, 1, 1))
    )


def test_the_memory_order_of_the_masks_changes_nothing():
    gt = _blocks((5, 5, 5), (5, 5, 20), (20, 5, 5))
    pred = _blocks((5, 5, 5), (6, 5, 20))
    c_order = prompt_metrics(gt, pred, SPACING, 3)
    f_order = prompt_metrics(np.asfortranarray(gt), np.asfortranarray(pred), SPACING, 3)
    assert c_order.lesion_rows_list == f_order.lesion_rows_list
    assert c_order.component_rows_list == f_order.component_rows_list
