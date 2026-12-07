"""The words and patterns the parser reads answers with: option letters, the reasoning block, and the vocabularies of
counts, sides, lung lobes, liver segments, organs and lesions."""

import re

LETTERS = "ABCDEFGH"

THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)
# A letter written first: "B", "(B)", "B. …", "B - …", or alone on its line; not "A lesion…".
LEADING_LETTER = re.compile(r"^\W*\(?([A-H])(?:[).:\]*,]|\s*[-\u2013\u2014\n]|\s*$)")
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
# Near a side, in its clause, words saying its organ holds no lesion: "the right kidney appears unremarkable",
# "normal left kidney", "the left kidney is clear" (but not "clear cell").
CLEAR_WORDS = {"normal", "unremarkable", "postoperative", "post", "postsurgical", "nephrectomy", "clear"}
# Where a clause ends: a full stop (not a decimal point), a semicolon, "!", "?", a new line.
CLAUSE_END = re.compile(r"[;!?\n]|\.(?!\d)")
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
