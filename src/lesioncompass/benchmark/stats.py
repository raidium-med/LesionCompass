"""The counts of a data directory, laid out as the tables of App. B.2 of the paper (Tab. 11 to 16).

`lesioncompass benchmark stats` prints them, so that a download or a build can be checked against the counts its
documentation gives. The files are read as for scoring, each checked against its manifest. The datasets are pooled;
only the organs, wordings and families found get a row or a column, and a count of zero prints as "–".
"""

from collections import defaultdict
from collections.abc import Hashable, Iterable, Sequence

from lesioncompass.benchmark.data import SPLITS, Manifest
from lesioncompass.benchmark.seg.prompts import CATEGORY_TO_WORDINGS, PROMPTS_PATH, Prompt, load_prompts
from lesioncompass.benchmark.vqa.questions import FORMATS, QUESTIONS_PATH, Question, load_questions

ORGANS = ("lung", "liver", "kidney", "pancreas", "colon")
ACROSS = "mixed"
SHORT_SPLITS = ("val", "test")
FORMAT_TO_FAMILIES = {
    "closed": ("presence", "size_category", "relative_position", "size_compare"),
    "mcq": (
        "organ_choice",
        "count",
        "region_choice",
        "laterality",
        "absence_choice",
        "size_compare",
        "location",
        "largest",
    ),
    "open": ("count", "laterality", "largest", "location"),
}
KEY_TO_LABEL = {"closed": "Yes / no", "mcq": "Multiple choice", "open": "Open", ACROSS: "Across"}
SPLIT_COLUMNS = (*SPLITS, "total", "short val", "short test")

Entry = tuple[Hashable, str, bool]
Rows = list[tuple[str, list[int]]]


def _label(key: str) -> str:
    return KEY_TO_LABEL.get(key, key.replace("_", " ").capitalize())


def _ordered(known: Sequence[str], found: Iterable[str]) -> list[str]:
    """The keys found: the known ones in their order, then the others, sorted."""
    found_set = set(found)
    return [key for key in known if key in found_set] + sorted(found_set - set(known))


def _by_split(entries: Iterable[Entry]) -> list[int]:
    """Distinct keys per split, in all, then in the short subsets of val and test."""
    split_to_keys: dict[str, set[Hashable]] = defaultdict(set)
    short_split_to_keys: dict[str, set[Hashable]] = defaultdict(set)
    for key, split, short in entries:
        split_to_keys[split].add(key)
        if short:
            short_split_to_keys[split].add(key)
    counts_list = [len(split_to_keys[split]) for split in SPLITS]
    return [*counts_list, sum(counts_list), *(len(short_split_to_keys[split]) for split in SHORT_SPLITS)]


def _table(title: str, header_list: Sequence[str], rows: Rows) -> str:
    lines_list = [f"### {title}", "", f"| {' | '.join(header_list)} |", "|---|" + "---:|" * (len(header_list) - 1)]
    for label, counts_list in rows:
        lines_list.append(f"| {label} | " + " | ".join(f"{count:,}" if count else "–" for count in counts_list) + " |")
    return "\n".join(lines_list)


def _prompt_entry(prompt: Prompt) -> Entry:
    return (prompt.dataset, prompt.prompt_id), prompt.split, prompt.short


def _lesion_entries(prompts_list: Iterable[Prompt]) -> list[Entry]:
    """The lesions the prompts name, each once per scan."""
    return [((p.dataset, p.scan_id, lesion_id), p.split, p.short) for p in prompts_list for lesion_id in p.lesion_ids]


def _prompt_groups(prompts_list: list[Prompt]) -> list[tuple[str, list[Prompt]]]:
    """The rows of Tab. 13 and 14: each category, then its wordings, then the total."""
    key_to_prompts: dict[tuple[str, ...], list[Prompt]] = defaultdict(list)
    for prompt in prompts_list:
        key_to_prompts[(prompt.category,)].append(prompt)
        key_to_prompts[(prompt.category, prompt.wording)].append(prompt)
    groups_list: list[tuple[str, list[Prompt]]] = []
    for category in _ordered(list(CATEGORY_TO_WORDINGS), {p.category for p in prompts_list}):
        members_list = key_to_prompts[(category,)]
        groups_list.append((f"**{_label(category)}**", members_list))
        wordings_list = _ordered(CATEGORY_TO_WORDINGS.get(category, ()), {p.wording for p in members_list})
        groups_list += [(wording, key_to_prompts[(category, wording)]) for wording in wordings_list]
    return [*groups_list, ("Total", prompts_list)]


def _question_groups(questions_list: list[Question]) -> list[tuple[str, list[Question]]]:
    """The rows of Tab. 15 and 16: each format, then its families, then the total."""
    key_to_questions: dict[tuple[str, ...], list[Question]] = defaultdict(list)
    for question in questions_list:
        key_to_questions[(question.format,)].append(question)
        key_to_questions[(question.format, question.family)].append(question)
    groups_list: list[tuple[str, list[Question]]] = []
    for answer_format in _ordered(FORMATS, {q.format for q in questions_list}):
        members_list = key_to_questions[(answer_format,)]
        groups_list.append((f"**{_label(answer_format)}**", members_list))
        families_list = _ordered(FORMAT_TO_FAMILIES.get(answer_format, ()), {q.family for q in members_list})
        groups_list += [(_label(family), key_to_questions[(answer_format, family)]) for family in families_list]
    return [*groups_list, ("Total", questions_list)]


def _n_simple(questions_list: Iterable[Question]) -> int:
    return sum(question.tier == "simple" for question in questions_list)


def stats_markdown(manifests_list: Sequence[Manifest]) -> str:
    """What the datasets hold, pooled: the tables of App. B.2 of the paper, in Markdown."""
    prompts_list: list[Prompt] = []
    questions_list: list[Question] = []
    for manifest in manifests_list:
        if PROMPTS_PATH in manifest.path_to_sha256:
            prompts_list += load_prompts(manifest)
        if QUESTIONS_PATH in manifest.path_to_sha256:
            questions_list += load_questions(manifest)

    def scan_entries(dataset: str | None) -> list[Entry]:
        return [
            ((item.dataset, item.scan_id), item.split, item.short)
            for item in (*prompts_list, *questions_list)
            if dataset in (None, item.dataset)
        ]

    size_rows: Rows = [("CT scans", _by_split(scan_entries(None)))]
    if len(manifests_list) > 1:
        size_rows += [(f"CT scans, {m.dataset}", _by_split(scan_entries(m.dataset))) for m in manifests_list]
    size_rows += [
        ("Lesions", _by_split(_lesion_entries(prompts_list))),
        ("Text prompts", _by_split(map(_prompt_entry, prompts_list))),
        ("VQA questions", _by_split(((q.dataset, q.id), q.split, q.short) for q in questions_list)),
    ]
    datasets = ", ".join(f"{manifest.dataset} {manifest.version}" for manifest in manifests_list)
    sections_list = [f"Datasets: {datasets}.", _table("Size (Tab. 11)", ("Count", *SPLIT_COLUMNS), size_rows)]

    if prompts_list:
        organs_list = _ordered(ORGANS, {p.organ for p in prompts_list})
        lesion_rows: Rows = [
            (_label(organ), _by_split(_lesion_entries(p for p in prompts_list if p.organ == organ)))
            for organ in organs_list
        ]
        lesion_rows.append(("Total", _by_split(_lesion_entries(prompts_list))))
        prompt_groups_list = _prompt_groups(prompts_list)
        organ_header = (*map(_label, organs_list), "Total")
        sections_list += [
            _table("Lesions per organ (Tab. 12)", ("Lesions", *SPLIT_COLUMNS), lesion_rows),
            _table(
                "Text prompts per category (Tab. 13)",
                ("Prompts", *SPLIT_COLUMNS),
                [(label, _by_split(map(_prompt_entry, members))) for label, members in prompt_groups_list],
            ),
            _table(
                "Text prompts per category and organ, all splits (Tab. 14)",
                ("Prompts", *organ_header),
                [
                    (label, [*(sum(p.organ == organ for p in members) for organ in organs_list), len(members)])
                    for label, members in prompt_groups_list
                ],
            ),
        ]

    if questions_list:
        organs_list = _ordered((*ORGANS, ACROSS), {q.organ for q in questions_list})
        question_groups_list = _question_groups(questions_list)
        sections_list += [
            _table(
                "VQA questions per family (Tab. 15)",
                ("Questions", *SPLITS, "total", "simple"),
                [
                    (label, [*_by_split(((q.dataset, q.id), q.split, False) for q in members)[:4], _n_simple(members)])
                    for label, members in question_groups_list
                ],
            ),
            _table(
                "VQA questions per family and organ, all splits (Tab. 16)",
                ("Questions", *map(_label, organs_list), "Total"),
                [
                    (label, [*(sum(q.organ == organ for q in members) for organ in organs_list), len(members)])
                    for label, members in question_groups_list
                ],
            ),
        ]
    return "\n\n".join(sections_list)
