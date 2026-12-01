import json
from pathlib import Path

import pytest

from lesionloc_bodyct.cli import main
from lesionloc_bodyct.data import DataError, read_manifests
from lesionloc_bodyct.vqa.metrics import score_questions, summarize
from lesionloc_bodyct.vqa.questions import load_questions
from lesionloc_bodyct.vqa.report import evaluate
from lesionloc_bodyct.vqa.submission import SubmissionError
from tests.helpers import write_jsonl, write_manifest

OPTIONS = ["left upper lobe", "right middle lobe", "right lower lobe"]


def _question(scan: str, index: int, fmt: str, answer: str, tier: str = "main", short: bool = False, **key) -> tuple:
    question_id = f"{scan}-{index:02d}"
    options = OPTIONS if fmt == "mcq" else []
    record = {"id": question_id, "scan_id": scan, "tier": tier, "format": fmt, "question": "Q?", "options": options}
    record |= {"split": "val" if scan.startswith("v") else "test", "short": short}
    defaults = {"family": "presence", "organ": "lung", "size_mm": 12.0, "reference_answer": answer}
    return record, {"id": question_id, "answer": answer, **defaults, **key}


def _write_vqa(dataset_dir: Path, name: str, pairs_list: list[tuple]) -> None:
    write_jsonl(dataset_dir / "vqa" / "questions.jsonl", [record for record, _ in pairs_list])
    write_jsonl(dataset_dir / "vqa" / "answers.jsonl", [key for _, key in pairs_list])
    write_manifest(dataset_dir, name)


def _pairs(scan: str) -> list[tuple]:
    return [
        _question(scan, 0, "closed", "yes", short=True),
        _question(scan, 1, "closed", "no", reference_answer="yes"),
        _question(scan, 2, "mcq", "B", short=True, family="region_choice", size_mm=4.0),
        _question(scan, 3, "open", "2", family="count", size_mm=None, reference_answer=None),
        _question(scan, 4, "closed", "yes", tier="simple", short=True, size_mm=30.0),
    ]


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    _write_vqa(root / "LIDC-IDRI", "LIDC-IDRI", [p for scan in ("s1", "s2", "s3", "v1") for p in _pairs(scan)])
    _write_vqa(root / "AbdomenAtlas-3.0", "AbdomenAtlas-3.0", [p for scan in ("a1", "a2") for p in _pairs(scan)])
    return root


def _submit(tmp_path: Path, id_to_answer: dict) -> Path:
    path = tmp_path / "answers.jsonl"
    write_jsonl(path, [{"id": i, "answer": a} for i, a in id_to_answer.items()])
    return path


def _oracle(data_dir: Path) -> dict[str, str]:
    return {q.id: q.answer for m in read_manifests(data_dir) for q in load_questions(m)}


def _evaluate(data_dir: Path, submission: Path, split: str = "test", subset: str = "full", datasets=None) -> dict:
    return evaluate(read_manifests(data_dir, datasets), read_manifests(data_dir), submission, split, subset)[0]


def test_canonical_answers_score_every_column_full(tmp_path, data_dir):
    result = _evaluate(data_dir, _submit(tmp_path, _oracle(data_dir)))
    assert set(result["scopes"]) == {"LIDC-IDRI", "AbdomenAtlas-3.0", "pooled"}
    columns = result["scopes"]["pooled"]["columns"]
    for column in ("simple", "closed", "mcq", "open", "micro", "macro"):
        assert columns[column]["accuracy"] == 1.0
        assert columns[column]["interval"] == [1.0, 1.0]
        assert columns[column]["unreadable"] == 0.0
    assert result["scopes"]["pooled"]["entry_check"] is True
    assert result["submission"]["n_missing"] == 0


def test_references_chance_and_prior(tmp_path, data_dir):
    columns = _evaluate(data_dir, _submit(tmp_path, _oracle(data_dir)))["scopes"]["LIDC-IDRI"]["columns"]
    assert columns["closed"]["chance"] == 0.5
    assert columns["mcq"]["chance"] == pytest.approx(1 / 3)
    assert columns["open"]["chance"] is None
    assert columns["closed"]["prior"] == 0.5
    assert columns["open"]["prior"] == 0.0
    assert columns["micro"]["prior"] == pytest.approx(2 / 4)
    assert columns["macro"]["prior"] == pytest.approx((0.5 + 1.0 + 0.0) / 3)
    assert columns["closed"]["gain_over_prior"]["value"] == 0.5


def test_free_text_is_parsed_and_unreadable_or_missing_answers_are_wrong(tmp_path, data_dir):
    id_to_answer = _oracle(data_dir)
    id_to_answer.update({"s1-00": "Yes, there is a nodule.", "s1-02": "The answer is B.", "s1-03": "Two nodules."})
    id_to_answer.update({"s2-00": "Maybe.", "s2-02": None})
    del id_to_answer["s3-00"]
    result = _evaluate(data_dir, _submit(tmp_path, id_to_answer))
    columns = result["scopes"]["LIDC-IDRI"]["columns"]
    assert columns["closed"]["accuracy"] == pytest.approx(4 / 6)
    assert columns["closed"]["unreadable"] == pytest.approx(2 / 6)
    assert columns["closed"]["missing"] == 1
    assert columns["mcq"]["accuracy"] == pytest.approx(2 / 3)
    assert columns["open"]["accuracy"] == 1.0
    assert columns["micro"]["accuracy"] == pytest.approx((4 + 2 + 3) / 12)
    assert columns["macro"]["accuracy"] == pytest.approx((4 / 6 + 2 / 3 + 1) / 3)
    assert result["submission"]["n_missing"] == 1


def test_the_short_subset_scores_its_questions_only_and_averages_its_formats(tmp_path, data_dir):
    result = _evaluate(data_dir, _submit(tmp_path, _oracle(data_dir)), subset="short")
    scope = result["scopes"]["LIDC-IDRI"]
    assert scope["n_questions"] == 9
    assert scope["columns"]["open"] == {"n": 0}
    assert scope["columns"]["macro"]["n"] == 6


def test_the_val_split_is_scored_on_its_own(tmp_path, data_dir):
    submission = _submit(tmp_path, _oracle(data_dir))
    result = _evaluate(data_dir, submission, split="val", datasets=["LIDC-IDRI"])
    assert (result["split"], result["scopes"]["LIDC-IDRI"]["n_questions"]) == ("val", 5)
    short = _evaluate(data_dir, submission, split="val", subset="short", datasets=["LIDC-IDRI"])
    assert short["scopes"]["LIDC-IDRI"]["n_questions"] == 3
    with pytest.raises(DataError, match="AbdomenAtlas-3.0 holds no question in the val split"):
        _evaluate(data_dir, submission, split="val")


def test_unknown_or_repeated_answers_are_refused(tmp_path, data_dir):
    with pytest.raises(SubmissionError, match="unknown questions"):
        _evaluate(data_dir, _submit(tmp_path, {"zz-00": "yes"}))
    path = tmp_path / "twice.jsonl"
    write_jsonl(path, [{"id": "s1-00", "answer": "yes"}, {"id": "s1-00", "answer": "no"}])
    with pytest.raises(SubmissionError, match="answered twice"):
        _evaluate(data_dir, path)
    path.write_text('{"id": "s1-00", "answer": 1}\n')
    with pytest.raises(SubmissionError, match="string or null"):
        _evaluate(data_dir, path)


def test_a_modified_key_is_refused(tmp_path, data_dir):
    answers = data_dir / "LIDC-IDRI" / "vqa" / "answers.jsonl"
    answers.write_text(answers.read_text().replace('"answer": "yes"', '"answer": "no"', 1))
    with pytest.raises(DataError, match="differs from manifest.json"):
        _evaluate(data_dir, _submit(tmp_path, {}))


def test_the_interval_resamples_scans_deterministically(data_dir):
    questions_list = [q for m in read_manifests(data_dir) for q in load_questions(m)]
    half = {q.id: q.answer for q in questions_list if q.scan_id in ("s1", "a1")}
    first = summarize(score_questions(questions_list, half))["columns"]["closed"]
    second = summarize(score_questions(questions_list, half))["columns"]["closed"]
    assert first == second
    assert first["interval"][0] <= first["accuracy"] <= first["interval"][1]
    assert first["interval"][0] < first["interval"][1]


def test_size_bands():
    from lesionloc_bodyct.vqa.questions import Question

    def band(size_mm):
        return Question(
            "i", "d", "s", "main", "closed", "Q?", (), "test", False, "yes", "presence", "lung", size_mm, None
        ).size_band

    assert [band(s) for s in (None, 4.9, 5.0, 10.0, 19.9, 20.0)] == [
        None,
        "<5 mm",
        "5-10 mm",
        "10-20 mm",
        "10-20 mm",
        ">=20 mm",
    ]


def test_cli_writes_the_report(tmp_path, data_dir, capsys):
    out = tmp_path / "out"
    assert (
        main(
            ["vqa", "--data-dir", str(data_dir), "--pred", str(_submit(tmp_path, _oracle(data_dir))), "--out", str(out)]
        )
        == 0
    )
    assert json.loads((out / "metrics.json").read_text())["task"] == "vqa"
    assert (out / "questions.csv").read_text().count("\n") == 26
    assert "| Submission | 100.0 [100.0, 100.0]" in capsys.readouterr().out
    assert main(["vqa", "--data-dir", str(data_dir), "--pred", str(tmp_path / "none.jsonl"), "--out", str(out)]) == 2
