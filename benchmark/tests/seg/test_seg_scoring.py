import json
import shutil
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from lesionloc_bodyct.cli import main
from lesionloc_bodyct.data import DataError, read_manifests
from lesionloc_bodyct.seg.report import evaluate, markdown
from lesionloc_bodyct.seg.submission import SubmissionError
from tests.helpers import write_jsonl, write_manifest

SHAPE = (30, 24, 20)
AFFINE = np.diag([0.8, 0.8, 2.0, 1.0])
AFFINE[:3, 3] = (-10.0, 5.0, 3.0)


def _cube(corner: tuple[int, int, int], size: int) -> np.ndarray:
    mask = np.zeros(SHAPE, dtype=np.uint8)
    x, y, z = corner
    mask[x : x + size, y : y + size, z : z + size] = 1
    return mask


SCANS = {
    "LIDC-IDRI": {
        "s1": {1: ((3, 3, 3), 4), 2: ((15, 12, 8), 5)},
        "s2": {1: ((10, 10, 10), 3)},
        "v1": {1: ((5, 5, 5), 4)},
    },
    "AbdomenAtlas-3.0": {"a1": {1: ((2, 2, 2), 6), 2: ((20, 15, 10), 4)}},
}
PROMPTS = {
    "LIDC-IDRI": [
        ("s1", 0, "whole_organ", "lung", "Organ (name)", [1, 2], True),
        ("s1", 1, "single_lesion", "lung", "Region", [1], True),
        ("s1", 2, "single_lesion", "lung", "Region", [1], False),
        ("s1", 3, "single_lesion", "lung", "Region + Size", [2], False),
        ("s1", 4, "multiple_lesions", "lung", "Region", [1, 2], True),
        ("s2", 0, "whole_organ", "lung", "Organ (adjective)", [1], False),
        ("s2", 1, "single_lesion", "lung", "Region", [1], True),
        ("v1", 0, "whole_organ", "lung", "Organ (name)", [1], True),
        ("v1", 1, "single_lesion", "lung", "Region", [1], False),
    ],
    "AbdomenAtlas-3.0": [
        ("a1", 0, "whole_organ", "liver", "Organ (name)", [1], True),
        ("a1", 1, "whole_organ", "kidney", "Organ (adjective)", [2], True),
        ("a1", 2, "single_lesion", "liver", "Region + Position (required)", [1], True),
    ],
}
SCAN_TO_SPLIT = {"v1": "val"}


def _mask(dataset: str, scan: str, lesion_ids: list[int]) -> np.ndarray:
    return np.maximum.reduce([_cube(*SCANS[dataset][scan][i]) for i in lesion_ids])


def _save(path: Path, mask: np.ndarray, affine: np.ndarray = AFFINE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), path)


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    for dataset, prompts in PROMPTS.items():
        records = []
        for scan, index, category, organ, wording, ids, short in prompts:
            prompt_id = f"{scan}-{index:03d}"
            records.append(
                {
                    "prompt_id": prompt_id,
                    "scan_id": scan,
                    "text": f"prompt {prompt_id}",
                    "category": category,
                    "organ": organ,
                    "wording": wording,
                    "lesion_ids": ids,
                    "split": SCAN_TO_SPLIT.get(scan, "test"),
                    "short": short,
                }
            )
            _save(root / dataset / "seg" / "masks" / scan / f"{prompt_id}.nii.gz", _mask(dataset, scan, ids))
        write_jsonl(root / dataset / "seg" / "prompts.jsonl", records)
        write_manifest(root / dataset, dataset)
    return root


def _oracle(data_dir: Path, out: Path) -> Path:
    for dataset in PROMPTS:
        shutil.copytree(data_dir / dataset / "seg" / "masks", out / dataset)
    return out


def _evaluate(data_dir: Path, pred: Path, split: str = "test", subset: str = "full", workers: int = 1, datasets=None):
    return evaluate(read_manifests(data_dir, datasets), read_manifests(data_dir), pred, split, subset, workers)


def _row(tables, scope: str, category: str, wording: str, organ: str = "global"):
    return tables.scope_to_tables[scope].scores.loc[(category, wording, organ)]


def test_the_ground_truth_scores_full(tmp_path, data_dir):
    result, tables = _evaluate(data_dir, _oracle(data_dir, tmp_path / "pred"))
    assert set(tables.scope_to_tables) == {"LIDC-IDRI", "AbdomenAtlas-3.0", "pooled"}
    pooled = tables.scope_to_tables["pooled"].scores
    assert (pooled["dice"] == 1.0).all() and (pooled["f1"] == 1.0).all() and (pooled["fp"] == 0.0).all()
    assert result["submission"]["n_missing"] == 0
    assert (tables.prompts["n_gt_derived"] == tables.prompts["n_lesions"]).all()


def test_units_fold_paraphrases_and_whole_organ_wordings(tmp_path, data_dir):
    _, tables = _evaluate(data_dir, _oracle(data_dir, tmp_path / "pred"))
    assert _row(tables, "LIDC-IDRI", "whole_organ", "all")["n"] == 2
    assert _row(tables, "LIDC-IDRI", "single_lesion", "Region")["n"] == 2
    assert _row(tables, "pooled", "single_lesion", "Region")["n"] == 2
    assert _row(tables, "pooled", "whole_organ", "all")["n"] == 4
    assert _row(tables, "pooled", "all", "all")["n"] == 5


def test_an_empty_submission_scores_zero_and_counts_every_prompt_missing(tmp_path, data_dir):
    (tmp_path / "empty").mkdir()
    result, tables = _evaluate(data_dir, tmp_path / "empty")
    assert result["submission"]["n_missing"] == 10
    pooled = tables.scope_to_tables["pooled"].scores
    for metric in ("dice", "f1", "recall", "precision", "fp"):
        assert (pooled[metric] == 0.0).all()
    assert pooled["dice_if_found"].isna().all()


def test_a_spurious_blob_is_a_false_positive(tmp_path, data_dir):
    pred = _oracle(data_dir, tmp_path / "pred")
    blob = _mask("LIDC-IDRI", "s2", [1]) | _cube((25, 2, 2), 3)
    _save(pred / "LIDC-IDRI" / "s2" / "s2-001.nii.gz", blob)
    _, tables = _evaluate(data_dir, pred)
    row = tables.prompts.set_index("prompt_id").loc["s2-001"]
    assert (row["tp"], row["fp"], row["n_pred"]) == (1, 1, 2)
    assert row["dice"] == pytest.approx(2 * 27 / (27 + 54))
    assert _row(tables, "LIDC-IDRI", "single_lesion", "Region")["precision"] == pytest.approx((1 + 0.5) / 2)


def test_masks_off_the_image_grid_are_refused(tmp_path, data_dir):
    pred = _oracle(data_dir, tmp_path / "pred")
    _save(pred / "LIDC-IDRI" / "s1" / "s1-001.nii.gz", np.zeros((30, 24, 21), np.uint8))
    with pytest.raises(SubmissionError, match="shape"):
        _evaluate(data_dir, pred)
    _save(pred / "LIDC-IDRI" / "s1" / "s1-001.nii.gz", _mask("LIDC-IDRI", "s1", [1]), np.diag([1.0, 1.0, 1.0, 1.0]))
    with pytest.raises(SubmissionError, match="affine"):
        _evaluate(data_dir, pred)


def test_unknown_masks_are_refused(tmp_path, data_dir):
    pred = _oracle(data_dir, tmp_path / "pred")
    _save(pred / "LIDC-IDRI" / "s1" / "s1-099.nii.gz", _mask("LIDC-IDRI", "s1", [1]))
    with pytest.raises(SubmissionError, match="unknown prompts"):
        _evaluate(data_dir, pred)


def test_a_zip_under_one_extra_folder_reads_as_the_directory(tmp_path, data_dir):
    pred = _oracle(data_dir, tmp_path / "pred")
    archive = tmp_path / "pred.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for path in pred.rglob("*.nii.gz"):
            zipped.write(path, f"my_model/{path.relative_to(pred).as_posix()}")
    _, from_zip = _evaluate(data_dir, archive)
    _, from_dir = _evaluate(data_dir, pred)
    assert from_zip.scope_to_tables["pooled"].scores.equals(from_dir.scope_to_tables["pooled"].scores)


def test_the_short_subset_scores_its_prompts_only(tmp_path, data_dir):
    result, tables = _evaluate(data_dir, _oracle(data_dir, tmp_path / "pred"), subset="short")
    assert result["submission"]["n_prompts"] == 7
    expected = {"s1-000", "s1-001", "s1-004", "s2-001", "a1-000", "a1-001", "a1-002"}
    assert set(tables.prompts["prompt_id"]) == expected


def test_the_val_split_is_scored_on_its_own(tmp_path, data_dir):
    pred = _oracle(data_dir, tmp_path / "pred")
    result, tables = _evaluate(data_dir, pred, split="val", datasets=["LIDC-IDRI"])
    assert result["split"] == "val"
    assert set(tables.prompts["prompt_id"]) == {"v1-000", "v1-001"}
    short_result, short = _evaluate(data_dir, pred, split="val", subset="short", datasets=["LIDC-IDRI"])
    assert set(short.prompts["prompt_id"]) == {"v1-000"}
    assert "| Whole organ | 1 | 100.0 | 100.0 |" in markdown(short_result, short)
    _, test = _evaluate(data_dir, pred)
    assert "v1" not in set(test.prompts["scan_id"])


def test_a_dataset_without_the_split_or_a_scan_in_two_splits_is_refused(tmp_path, data_dir):
    pred = _oracle(data_dir, tmp_path / "pred")
    with pytest.raises(DataError, match="AbdomenAtlas-3.0 holds no prompt in the val split"):
        _evaluate(data_dir, pred, split="val")
    prompts = data_dir / "LIDC-IDRI" / "seg" / "prompts.jsonl"
    prompts.write_text(prompts.read_text().replace('"split": "test"', '"split": "val"', 1))
    write_manifest(data_dir / "LIDC-IDRI", "LIDC-IDRI")
    with pytest.raises(DataError, match="puts scan s1 in two splits"):
        _evaluate(data_dir, pred)


def test_workers_give_the_same_tables(tmp_path, data_dir):
    pred = tmp_path / "pred"
    _oracle(data_dir, pred)
    _save(pred / "LIDC-IDRI" / "s1" / "s1-000.nii.gz", _mask("LIDC-IDRI", "s1", [1]))
    _, serial = _evaluate(data_dir, pred)
    _, parallel = _evaluate(data_dir, pred, workers=2)
    assert serial.prompts.equals(parallel.prompts)
    assert serial.scope_to_tables["pooled"].size_scores.equals(parallel.scope_to_tables["pooled"].size_scores)


def test_cli_writes_the_report(tmp_path, data_dir, capsys):
    out = tmp_path / "out"
    pred = _oracle(data_dir, tmp_path / "pred")
    assert main(["seg", "--data-dir", str(data_dir), "--pred", str(pred), "--out", str(out)]) == 0
    assert json.loads((out / "metrics.json").read_text())["task"] == "seg"
    for name in ("prompts", "lesions", "components", "scores", "scores_by_size"):
        assert (out / f"{name}.csv").exists()
    assert "| Grounding benefit |" in capsys.readouterr().out
    for name in ("summary", "grounding"):
        assert (out / f"{name}.csv").exists()


def _grounding(tables, scope: str, category: str, wording: str, organ: str = "lung"):
    return tables.scope_to_tables[scope].grounding.loc[(category, wording, organ)]


def test_the_whole_organ_reference_pays_for_the_lesions_a_prompt_excludes(tmp_path, data_dir):
    _, tables = _evaluate(data_dir, _oracle(data_dir, tmp_path / "pred"))
    prompts = tables.prompts.set_index("prompt_id")
    assert prompts.loc["s1-001", "dice_whole_organ_pred"] == pytest.approx(2 * 64 / (64 + 64 + 125))
    assert prompts.loc["s1-001", "f1_whole_organ_pred"] == pytest.approx(2 / 3)
    assert prompts.loc["s1-004", "dice_whole_organ_pred"] == 1.0
    assert prompts.loc["s1-000", "n_whole_organ_prompts"] == 0
    basic = _grounding(tables, "LIDC-IDRI", "single_lesion", "Region")
    assert basic["n"] == 2
    assert basic["dice_whole_organ_pred"] == pytest.approx((2 * 64 / 253 + 1) / 2)
    assert basic["benefit_f1"] == pytest.approx(1 - (2 / 3 + 1) / 2)
    summary = tables.scope_to_tables["pooled"].summary
    assert summary.loc[("Grounded", "global"), "dice"] == 1.0
    assert summary.loc[("Grounding benefit", "global"), "dice"] > 0


def test_single_lesion_prompts_are_split_by_the_lesions_of_their_scan(tmp_path, data_dir):
    _, tables = _evaluate(data_dir, _oracle(data_dir, tmp_path / "pred"))
    one = _grounding(tables, "LIDC-IDRI", "single_lesion_by_scan", "scan with one lesion")
    several = _grounding(tables, "LIDC-IDRI", "single_lesion_by_scan", "scan with several lesions")
    assert (one["n"], one["benefit_dice"]) == (1, 0.0)
    assert several["n"] == 2 and several["benefit_dice"] > 0


def test_a_model_giving_every_prompt_its_organ_mask_has_no_benefit(tmp_path, data_dir):
    pred = tmp_path / "pred"
    for dataset, prompts in PROMPTS.items():
        for scan, index, _, organ, _, _, _ in prompts:
            organ_ids = sorted({i for s, _, _, o, _, ids, _ in prompts if s == scan and o == organ for i in ids})
            _save(pred / dataset / scan / f"{scan}-{index:03d}.nii.gz", _mask(dataset, scan, organ_ids))
    _, tables = _evaluate(data_dir, pred)
    benefit = tables.scope_to_tables["pooled"].summary.loc[("Grounding benefit", "global")]
    assert (benefit["dice"], benefit["f1"]) == (0.0, 0.0)


def test_a_grounded_prompt_without_a_whole_organ_prompt_is_its_own_reference(tmp_path, data_dir):
    pred = _oracle(data_dir, tmp_path / "pred")
    _save(pred / "LIDC-IDRI" / "s2" / "s2-001.nii.gz", _cube((0, 0, 0), 3))
    _, tables = _evaluate(data_dir, pred, subset="short")
    row = tables.prompts.set_index("prompt_id").loc["s2-001"]
    assert row["n_whole_organ_prompts"] == 0
    assert (row["dice_whole_organ_pred"], row["f1_whole_organ_pred"]) == (row["dice"], 0.0)
    assert _grounding(tables, "LIDC-IDRI", "single_lesion", "Region")["n"] == 2


def test_all_prompts_weighs_the_whole_organ_and_the_grounded_rows_by_their_units(tmp_path, data_dir):
    _, tables = _evaluate(data_dir, _oracle(data_dir, tmp_path / "pred"))
    summary = tables.scope_to_tables["pooled"].summary.xs("global", level="organ")
    whole, grounded, every = summary.loc["Whole organ"], summary.loc["Grounded"], summary.loc["All prompts"]
    assert every["n"] == whole["n"] + grounded["n"]
    expected = (whole["f1"] * whole["n"] + grounded["f1"] * grounded["n"]) / every["n"]
    assert every["f1"] == pytest.approx(expected)


def test_components_of_prompts_out_of_the_table_do_not_shift_the_size_scores(tmp_path, data_dir):
    from lesionloc_bodyct.seg.scores import model_scores
    from lesionloc_bodyct.seg.sizes import size_scores, size_units

    pred = _oracle(data_dir, tmp_path / "pred")
    _save(pred / "LIDC-IDRI" / "s1" / "s1-001.nii.gz", _mask("LIDC-IDRI", "s1", [1]) | _cube((25, 2, 2), 2))
    _, tables = _evaluate(data_dir, pred)
    prompts, lesions, components = tables.prompts, tables.lesions, tables.components
    kept = prompts[prompts["prompt_id"] != "s1-000"]
    expected = size_scores(
        size_units(kept, lesions, components[components["prompt_id"] != "s1-000"]), model_scores(kept, lesions)
    )
    got = size_scores(size_units(kept, lesions, components), model_scores(kept, lesions))
    assert got.equals(expected)


def test_a_wording_outside_its_category_is_refused(tmp_path, data_dir):
    prompts = data_dir / "LIDC-IDRI" / "seg" / "prompts.jsonl"
    prompts.write_text(prompts.read_text().replace('"Region + Size"', '"basic"'))
    write_manifest(data_dir / "LIDC-IDRI", "LIDC-IDRI")
    with pytest.raises(DataError, match="wording 'basic'"):
        _evaluate(data_dir, _oracle(data_dir, tmp_path / "pred"))
