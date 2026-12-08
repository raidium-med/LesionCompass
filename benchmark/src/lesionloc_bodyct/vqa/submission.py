"""Read a VQA submission: JSON lines ``{"id": ..., "answer": ...}``, in a file or in the `.jsonl` files of a zip."""

import json
import zipfile
from pathlib import Path


class SubmissionError(ValueError):
    """The submission does not follow the expected format."""


def _lines(path: Path) -> list[tuple[str, str]]:
    """Each non-empty line, with where it comes from for the error messages."""
    if not path.is_file():
        raise SubmissionError(f"{path} is not a file")
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            names_list = sorted(n for n in archive.namelist() if n.endswith(".jsonl") and not n.startswith("__MACOSX"))
            if not names_list:
                raise SubmissionError(f"{path} holds no .jsonl file")
            texts_list = [(name, archive.read(name).decode("utf-8")) for name in names_list]
    else:
        texts_list = [(path.name, path.read_text(encoding="utf-8"))]
    return [
        (f"{name}:{number}", line)
        for name, text in texts_list
        for number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    ]


def read_submission(path: Path) -> dict[str, str | None]:
    """The submitted answer to each question, by id; ``None`` for an explicit null."""
    id_to_answer: dict[str, str | None] = {}
    for where, line in _lines(path):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise SubmissionError(f"{where}: not a JSON object ({error})") from None
        if not isinstance(record, dict) or "id" not in record or "answer" not in record:
            raise SubmissionError(f'{where}: each line must be {{"id": ..., "answer": ...}}')
        answer = record["answer"]
        if answer is not None and not isinstance(answer, str):
            raise SubmissionError(f"{where}: the answer must be a string or null, got {type(answer).__name__}")
        question_id = str(record["id"])
        if question_id in id_to_answer:
            raise SubmissionError(f"{where}: question {question_id} answered twice")
        id_to_answer[question_id] = answer
    return id_to_answer
