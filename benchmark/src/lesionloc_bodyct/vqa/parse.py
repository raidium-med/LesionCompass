"""From a submitted answer to the benchmark's canonical one: ``yes`` / ``no``, an option's letter, or for an open
question the one word of its family's vocabulary it commits to.

Strict on purpose: an answer that cannot be read is ``None`` and scores as wrong, its share reported apart. A fallback
to the most similar option would credit a model for text it never committed to.
"""

import re

LETTERS = "ABCDEFGH"

THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)
LEADING_LETTER = re.compile(r"^\W*\(?([A-H])(?:[).:\]*,]|\s*$)")
# "The answer is B" before "option B": a text naming both commits to the first.
ANSWER_LETTER = re.compile(r"\b(?i:answer)\b\s*(?i:is)?\s*:?\s*\(?([A-H])\)?(?![A-Za-z])")
OPTION_LETTER = re.compile(r"\b(?i:option|choice)\b\s*:?\s*\(?([A-H])\)?(?![A-Za-z])")
# The words naming an organ that an option names alone: "pancreatic head" names the pancreas.
ORGAN_TO_WORDS = {
    "colon": {"colon", "colonic"},
    "kidneys": {"kidney", "kidneys", "renal"},
    "liver": {"liver", "hepatic"},
    "pancreas": {"pancreas", "pancreatic"},
}
NEGATIONS = {"no", "not", "none", "without"}
NUMBER_WORDS = dict(
    zip(("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"), map(str, range(1, 11)))
)
# Words, and numbers kept whole with their decimals and suffix: "1.5cm" is a size, "4a" a segment.
TOKEN = re.compile(r"\d+(?:[.,]\d+)?[a-z]*|[a-z][a-z0-9]*")
SIDES = {"left", "right"}
BOTH_WORDS = {"both", "bilateral", "bilaterally"}
UNIT_WORDS = {"mm", "cm", "ml", "cc", "x", "by", "millimeter", "millimeters", "centimeter", "centimeters", "percent"}
# Before a number, words making it a bound: "more than 10", "at least 3", "at most 2".
BOUND_WORDS = {"than", "least", "most"}
VAGUE_WORDS = {"multiple", "several", "numerous", "many", "few", "some", "various", "innumerable", "countless"}
ZERO_WORDS = {"no", "none", "zero"}
SINGLE_WORDS = {"a", "an", "single", "solitary"}
SINGULAR_LESION_WORDS = {"lesion", "nodule", "mass", "tumor", "tumour", "cyst", "focus", "metastasis", "hypodensity"}
PLURAL_LESION_WORDS = {
    "lesions",
    "nodules",
    "masses",
    "tumors",
    "tumours",
    "cysts",
    "foci",
    "metastases",
    "hypodensities",
}
LESION_WORDS = SINGULAR_LESION_WORDS | PLURAL_LESION_WORDS
OTHER_WORDS = {"another", "other", "additional", "second", "further"}
# After a side, words saying its organ holds no lesion: "the right kidney appears unremarkable".
CLEAR_WORDS = {"normal", "unremarkable", "postoperative", "post", "postsurgical", "nephrectomy"}
LOBE_LEVELS = {"upper": "upper", "superior": "upper", "middle": "middle", "lower": "lower", "inferior": "lower"}
_LEVEL = "(?P<level>upper|superior|middle|lower|inferior)"
LOBE_PATTERNS = (
    re.compile(rf"\b(?P<side>left|right) (?:lung (?:s )?)?{_LEVEL} lobe\b"),
    re.compile(rf"\b{_LEVEL} lobe of (?:the )?(?P<side>left|right) lung\b"),
)
LOBE_ABBREVIATIONS = {
    "rul": "right upper lobe",
    "rml": "right middle lobe",
    "rll": "right lower lobe",
    "lul": "left upper lobe",
    "lll": "left lower lobe",
}
# The lingula is part of the left upper lobe.
LINGULA_WORDS = {"lingula", "lingular"}
ROMAN = ("i", "ii", "iii", "iv", "v", "vi", "vii", "viii")
SEGMENT_WORDS = {"segment", "segments", "couinaud"}
SEGMENT_TOKEN = re.compile(r"s(?:eg)?([1-8])[ab]?")
SEGMENT_NUMERAL = re.compile(r"([1-8]|i{1,3}|iv|vi{0,3})[ab]?")
LIST_WORDS = {"and", "or", "to", "through"}


def parse_answer(raw: str | None, fmt: str, options: tuple[str, ...], family: str, organ: str) -> str | None:
    """The canonical answer a submitted text commits to, ``None`` if it commits to none. Reasoning is ignored: a
    ``<think>…</think>`` block, or everything up to the last ``</think>`` when the opening tag came from the prompt."""
    if raw is None:
        return None
    text = THINKING.sub("", raw).rpartition("</think>")[2].strip()
    if fmt == "closed":
        return parse_yes_no(text)
    if fmt == "mcq":
        return parse_letter(text, options)
    if fmt == "open":
        return parse_open(text, family, organ)
    raise ValueError(f"unknown question format {fmt!r}")


def parse_yes_no(text: str) -> str | None:
    """``yes`` or ``no``: the first word if it is one, else the only one of the two the text says."""
    words_list = re.findall(r"[a-z]+", text.lower())
    if words_list and words_list[0] in ("yes", "no"):
        return words_list[0]
    said = {word for word in words_list if word in ("yes", "no")}
    return said.pop() if len(said) == 1 else None


def _normalize(text: str) -> str:
    """Lower-case words, numbers written in figures: "Five lesions" and "5 lesions" read the same."""
    return " ".join(NUMBER_WORDS.get(word, word) for word in re.findall(r"[a-z0-9]+", text.lower()))


def parse_letter(text: str, options: tuple[str, ...]) -> str | None:
    """The letter of the chosen option: written first ("B", "(B)", "B. …"), named ("the answer is B"), the only
    option whose text the answer gives -- whole words only, so "segment I" never reads inside "segment II" --, or,
    among options naming an organ, the only one whose organ the answer names ("pancreatic head", "left kidney"), and
    "bilateral" for the only option saying "both" -- unless it negates: "no renal mass" chooses nothing."""
    letters = LETTERS[: len(options)]
    for pattern in (LEADING_LETTER, ANSWER_LETTER, OPTION_LETTER):
        match = pattern.search(text)
        if match and match.group(1) in letters:
            return match.group(1)
    normalized = _normalize(text)
    exact_list = [letter for letter, option in zip(letters, options) if _normalize(option) == normalized]
    if len(exact_list) == 1:
        return exact_list[0]
    named_list = [
        letter
        for letter, option in zip(letters, options)
        if _normalize(option) and re.search(rf"\b{re.escape(_normalize(option))}\b", normalized)
    ]
    if named_list:
        return named_list[0] if len(named_list) == 1 else None
    words = set(normalized.split())
    if words & NEGATIONS:
        return None
    if "bilateral" in words:
        both_list = [letter for letter, option in zip(letters, options) if "both" in _normalize(option).split()]
        if len(both_list) == 1:
            return both_list[0]
    organ_list = [
        letter
        for letter, option in zip(letters, options)
        if ORGAN_TO_WORDS.get(_normalize(option).removeprefix("the "), set()) & words
    ]
    return organ_list[0] if len(organ_list) == 1 else None


def parse_open(text: str, family: str, organ: str) -> str | None:
    """An open answer read as the one word of its family's vocabulary it commits to, written as the question's
    canonical answer: a count, a side, a lung lobe, a liver segment, a kidney. Naming two (a hedge between candidates,
    a list) reads as nothing; so does a family without a vocabulary yet (lymph node stations)."""
    tokens_list = [NUMBER_WORDS.get(token, token) for token in TOKEN.findall(text.lower())]
    if family == "count":
        return parse_count(tokens_list)
    if family == "laterality":
        return parse_side(tokens_list)
    if organ == "kidney":
        side = parse_side(tokens_list)
        return f"{side} kidney" if side in SIDES else side
    if organ == "lung":
        return parse_lobe(tokens_list)
    if organ == "liver":
        return parse_segment(tokens_list)
    return None


def _segment_list(tokens_list: list[str]) -> set[int]:
    """Where the numerals naming segments are: every one listed after "segment(s)" ("segment 6/7", "segments 5 and
    6")."""
    indices = set()
    for i, token in enumerate(tokens_list):
        if token in SEGMENT_WORDS:
            for j in range(i + 1, len(tokens_list)):
                if _segment_number(tokens_list[j]) is not None:
                    indices.add(j)
                elif tokens_list[j] not in LIST_WORDS:
                    break
    return indices


def parse_count(tokens_list: list[str]) -> str | None:
    """The count the answer states: 0 when it opens on "no" / "none"; the only whole number given as a count -- not
    one naming a segment, not a size --, or a stated count before its breakdown ("two lesions, one in … and one in
    …") -- not when it is itself a part ("4 lesions in the right kidney and 3 in the left"); else 1 when the only
    lesion it names is one ("a small lesion", "a single lesion"). A bound ("more than 10"), a vague quantifier
    before any number ("multiple lesions, one of them …"), a hedge ("2 or 3") read as nothing."""
    if tokens_list and tokens_list[0] in ZERO_WORDS:
        return "0"
    segment_numerals = _segment_list(tokens_list)
    counted_list = [
        i
        for i, token in enumerate(tokens_list)
        if token.isdigit()
        and i not in segment_numerals
        and (i == 0 or tokens_list[i - 1] not in {"x", "by"})
        and (i + 1 == len(tokens_list) or tokens_list[i + 1] not in UNIT_WORDS)
    ]
    if any(i > 0 and tokens_list[i - 1] in BOUND_WORDS for i in counted_list):
        return None
    first_vague = next((i for i, token in enumerate(tokens_list) if token in VAGUE_WORDS), len(tokens_list))
    if counted_list:
        first = counted_list[0]
        if first_vague < first:
            return None
        values_list = [int(tokens_list[i]) for i in counted_list]
        if len(set(values_list)) == 1:
            return str(values_list[0])
        stated, rest = values_list[0], sum(values_list[1:])
        following = tokens_list[first + 1 : first + 4]
        named = next((first + 1 + k for k, token in enumerate(following) if token in LESION_WORDS), None)
        if named is None or "or" in following[:1]:
            return None
        located = tokens_list[named + 1 : named + 2] == ["in"]
        if stated == rest or (stated > rest and not located):
            return str(stated)
        return None
    if first_vague < len(tokens_list) or OTHER_WORDS & set(tokens_list):
        return None
    named_list = [i for i, token in enumerate(tokens_list) if token in LESION_WORDS]
    one = len(named_list) == 1 and tokens_list[named_list[0]] in SINGULAR_LESION_WORDS
    return "1" if one and SINGLE_WORDS & set(tokens_list[max(0, named_list[0] - 4) : named_list[0]]) else None


def parse_side(tokens_list: list[str]) -> str | None:
    """``left``, ``right`` or ``both`` ("bilateral", or the two sides named). A side said clear ("the right kidney
    appears unremarkable") does not count; a negation just before a side ("not left") or an "or" next to one ("left or
    right") reads as nothing."""
    sides, both = set(), False
    for i, token in enumerate(tokens_list):
        if token not in SIDES | BOTH_WORDS:
            continue
        if NEGATIONS & set(tokens_list[max(0, i - 3) : i]) or "or" in tokens_list[max(0, i - 1) : i + 2]:
            return None
        if token in BOTH_WORDS:
            both = True
        elif not CLEAR_WORDS & set(tokens_list[i + 1 : i + 4]):
            sides.add(token)
    if both or len(sides) == 2:
        return "both"
    return sides.pop() if sides else None


def parse_lobe(tokens_list: list[str]) -> str | None:
    """The one lung lobe named: "right upper lobe", "upper lobe of the right lung", "RUL", the lingula."""
    text = " ".join(tokens_list)
    labels = {
        f"{m['side']} {LOBE_LEVELS[m['level']]} lobe" for pattern in LOBE_PATTERNS for m in pattern.finditer(text)
    }
    labels |= {LOBE_ABBREVIATIONS[token] for token in tokens_list if token in LOBE_ABBREVIATIONS}
    if LINGULA_WORDS & set(tokens_list):
        labels.add("left upper lobe")
    return labels.pop() if len(labels) == 1 else None


def _segment_number(token: str) -> int | None:
    match = SEGMENT_NUMERAL.fullmatch(token)
    if match is None:
        return None
    numeral = match[1]
    return int(numeral) if numeral.isdigit() else ROMAN.index(numeral) + 1


def parse_segment(tokens_list: list[str]) -> str | None:
    """The one Couinaud segment named: "segment VII", "segment 7", "S7", "segment 4a" (IV), the caudate lobe (I), or a
    numeral alone. Every numeral listed after "segment(s)" counts: "segments VII and VIII" reads as nothing."""
    numbers = set()
    for i, token in enumerate(tokens_list):
        if match := SEGMENT_TOKEN.fullmatch(token):
            numbers.add(int(match[1]))
        if token == "caudate":
            numbers.add(1)
        if token in SEGMENT_WORDS:
            for following in tokens_list[i + 1 :]:
                number = _segment_number(following)
                if number is not None:
                    numbers.add(number)
                elif following not in LIST_WORDS:
                    break
    if not numbers and len(tokens_list) == 1 and (number := _segment_number(tokens_list[0])) is not None:
        numbers.add(number)
    return f"liver segment {ROMAN[numbers.pop() - 1].upper()}" if len(numbers) == 1 else None
