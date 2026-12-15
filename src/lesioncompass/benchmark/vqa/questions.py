"""The VQA questions of a dataset directory, each joined with its answer key (`vqa/questions.jsonl`,
`vqa/answers.jsonl`)."""

from dataclasses import dataclass

from lesioncompass.benchmark.data import DataError, Manifest, check_splits
from lesioncompass.benchmark.vqa.vocabulary import LETTERS

QUESTIONS_PATH = "vqa/questions.jsonl"
ANSWERS_PATH = "vqa/answers.jsonl"
TIERS = ("main", "simple")
FORMATS = ("closed", "mcq", "open")
SIZE_EDGES_MM = (5, 10, 20)
SIZE_BANDS = ("<5 mm", "5-10 mm", "10-20 mm", ">=20 mm")


@dataclass(frozen=True)
class Question:
    id: str
    dataset: str
    scan_id: str
    tier: str
    format: str
    text: str
    options: tuple[str, ...]
    split: str
    short: bool
    answer: str
    family: str
    organ: str
    size_mm: float | None
    prior_answer: str | None

    @property
    def chance(self) -> float | None:
        """One half on a yes / no question, one over the number of options on a multiple choice, none on an open one."""
        if self.format == "closed":
            return 0.5
        return 1 / len(self.options) if self.format == "mcq" else None

    @property
    def size_band(self) -> str | None:
        if self.size_mm is None:
            return None
        return SIZE_BANDS[sum(self.size_mm >= edge for edge in SIZE_EDGES_MM)]


def _question(manifest: Manifest, record: dict, key: dict) -> Question:
    question = Question(
        id=str(record["id"]),
        dataset=manifest.dataset,
        scan_id=str(record["scan_id"]),
        tier=str(record["tier"]),
        format=str(record["format"]),
        text=str(record["question"]),
        options=tuple(str(option) for option in record["options"]),
        split=str(record["split"]),
        short=bool(record["short"]),
        answer=str(key["answer"]),
        family=str(key["family"]),
        organ=str(key["organ"]),
        size_mm=None if key["size_mm"] is None else float(key["size_mm"]),
        prior_answer=None if key["prior_answer"] is None else str(key["prior_answer"]),
    )
    if question.tier not in TIERS or question.format not in FORMATS:
        raise DataError(
            f"{manifest.dataset}: question {question.id} has tier {question.tier!r}, format {question.format!r}"
        )
    if question.format == "mcq" and question.answer not in LETTERS[: len(question.options)]:
        raise DataError(f"{manifest.dataset}: question {question.id} answers {question.answer!r} out of its options")
    if question.format == "closed" and question.answer not in ("yes", "no"):
        raise DataError(f"{manifest.dataset}: closed question {question.id} answers {question.answer!r}")
    return question


def load_questions(manifest: Manifest) -> list[Question]:
    """Every question of the dataset with its answer key; the two files must hold the same ids."""
    records_list = manifest.read_jsonl(QUESTIONS_PATH)
    id_to_key = {str(key["id"]): key for key in manifest.read_jsonl(ANSWERS_PATH)}
    ids_list = [str(record["id"]) for record in records_list]
    if len(set(ids_list)) != len(ids_list):
        raise DataError(f"{manifest.dataset}: {QUESTIONS_PATH} repeats question ids")
    if set(ids_list) != set(id_to_key):
        raise DataError(f"{manifest.dataset}: {QUESTIONS_PATH} and {ANSWERS_PATH} do not hold the same question ids")
    questions_list = [_question(manifest, record, id_to_key[str(record["id"])]) for record in records_list]
    check_splits(manifest.dataset, QUESTIONS_PATH, questions_list)
    return questions_list
