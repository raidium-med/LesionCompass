import pytest

from lesionloc_bodyct.vqa.parse import parse_answer, parse_letter, parse_open, parse_yes_no


@pytest.mark.parametrize(
    ("text", "answer"),
    [("Yes.", "yes"), ("No, there is not.", "no"), ("There is no lesion.", "no"), ("It is not clear", None)],
)
def test_closed_answers_are_read_strictly(text, answer):
    assert parse_yes_no(text) == answer


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("B", "B"),
        ("(B)", "B"),
        ("B) liver segment II", "B"),
        ("The answer is D.", "D"),
        ("A lesion is present", None),
        ("liver segment II", "D"),
        ("It lies in the liver segment I.", "C"),
        ("left kidney or right kidney", None),
        ("E", None),
    ],
)
def test_letters_are_read_strictly(text, answer):
    options = ("left kidney", "right kidney", "liver segment I", "liver segment II")
    assert parse_letter(text, options) == answer


@pytest.mark.parametrize(
    ("text", "letter"),
    [
        ("Pancreatic head.", "B"),
        ("Left kidney.", "A"),
        ("Renal mass.", "A"),
        ("Pancreatic head and right kidney.", None),
        ("No renal mass, cyst, or obstruction.", None),
        ("Liver.", None),
        ("Bowel.", None),
    ],
)
def test_an_answer_naming_the_organ_of_one_option_reads_as_that_option(text, letter):
    assert parse_letter(text, ("kidneys", "pancreas")) == letter


@pytest.mark.parametrize(
    ("text", "options", "letter"),
    [
        ("Five small indeterminate lesions are seen.", ("2", "4", "5", "1"), "C"),
        ("Two.", ("2", "4", "5", "1"), "A"),
        ("Multiple.", ("2", "4", "5", "1"), None),
        ("Bilateral.", ("the right kidney", "both kidneys", "the left kidney"), "B"),
        ("No bilateral lesions.", ("the right kidney", "both kidneys", "the left kidney"), None),
    ],
)
def test_numbers_in_words_and_bilateral_read_as_their_option(text, options, letter):
    assert parse_letter(text, options) == letter


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("2", "2"),
        ("Two lesions.", "2"),
        ("There are 3 lesions in the left lung.", "3"),
        ("A single lesion.", "1"),
        ("None.", "0"),
        ("2 lesions, measuring 12 mm and 8 mm.", "2"),
        ("One lesion of 1.5 cm in segment 7.", "1"),
        ("2 or 3", None),
        ("There are 2 lesions: one in the RUL and one in the LLL.", "2"),
        ("Two renal lesions are seen, one in the left kidney and a smaller one in the right kidney.", "2"),
        ("3 lesions: 2 in the right kidney and 1 in the left kidney.", "3"),
        ("There are 4 lesions in the right kidney and 3 in the left kidney.", None),
        ("Two liver lesions are present: one in the left lobe and a tiny lesion in the right lobe.", "2"),
        ("Two renal cysts, including one larger cyst and another smaller one.", "2"),
        ("Two lesions in segments 5 and 6.", "2"),
        ("Lesions in segment 6/7.", None),
        ("There is a small low-density lesion in the left kidney.", "1"),
        ("A lesion in the liver and a cyst in the right kidney.", None),
        ("A dominant lesion and additional small lesions.", None),
        ("There are small renal lesions, including a tiny cortical focus.", None),
        ("Bilateral nodular findings, including a small right lower lobe nodule and a tiny left apical nodule.", None),
        ("No. The kidneys are unremarkable.", "0"),
        ("There are small renal hypodensities. No hydronephrosis is present.", None),
        ("Multiple.", None),
        ("Multiple lesions in the left kidney, one of them larger.", None),
        ("A few small lesions.", None),
        ("More than 10", None),
        ("At least 3 lesions.", None),
    ],
)
def test_an_open_count_is_the_count_the_answer_states(text, answer):
    assert parse_open(text, "count", "lung") == answer


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("Left.", "left"),
        ("In the right lung.", "right"),
        ("Right upper lobe.", "right"),
        ("Bilateral.", "both"),
        ("Both lungs.", "both"),
        ("The right and left lungs.", "both"),
        ("Left or right.", None),
        ("On the left, on the right, or on both sides.", None),
        ("Right, not left.", None),
        ("Unclear.", None),
        ("The renal lesions are bilateral, with no associated hydronephrosis.", "both"),
        ("Bilateral, cystic or indeterminate.", "both"),
        ("The lesions are in the left kidney. The right kidney appears unremarkable.", "left"),
        ("The lesion is in the right kidney. The left kidney shows post-operative change.", "right"),
    ],
)
def test_an_open_side_is_read_strictly(text, answer):
    assert parse_open(text, "laterality", "lung") == answer


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("Right upper lobe.", "right upper lobe"),
        ("RUL", "right upper lobe"),
        ("Upper lobe of the left lung.", "left upper lobe"),
        ("Left lung's inferior lobe.", "left lower lobe"),
        ("Lingula.", "left upper lobe"),
        ("Right upper lobe (RUL).", "right upper lobe"),
        ("Right upper or middle lobe.", None),
        ("Right lower lobe, not the right middle lobe.", None),
        ("Right lung.", None),
    ],
)
def test_an_open_lobe_is_the_one_lobe_named(text, answer):
    assert parse_open(text, "location", "lung") == answer


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("Segment VII.", "liver segment VII"),
        ("Liver segment 7", "liver segment VII"),
        ("S7", "liver segment VII"),
        ("seven", "liver segment VII"),
        ("VIII", "liver segment VIII"),
        ("Segment IVa.", "liver segment IV"),
        ("segment 4b", "liver segment IV"),
        ("Caudate lobe.", "liver segment I"),
        ("Couinaud segment II", "liver segment II"),
        ("Segments VII and VIII.", None),
        ("Segment VII/VIII", None),
        ("Right hepatic lobe.", None),
    ],
)
def test_an_open_liver_segment_is_the_one_segment_named(text, answer):
    assert parse_open(text, "location", "liver") == answer


@pytest.mark.parametrize(
    ("text", "answer"), [("Left kidney.", "left kidney"), ("Right.", "right kidney"), ("Both kidneys.", "both")]
)
def test_an_open_kidney_is_named_as_its_canonical_answer(text, answer):
    assert parse_open(text, "largest", "kidney") == answer


def test_a_think_block_is_ignored_and_each_format_goes_to_its_reader():
    assert parse_answer("<think>Maybe 3.</think>Two.", "open", (), "count", "liver") == "2"
    assert parse_answer("<think>yes?</think> No.", "closed", (), "presence", "lung") == "no"
    assert parse_answer("B", "mcq", ("liver", "kidneys"), "organ_choice", "mixed") == "B"
    assert parse_answer(None, "closed", (), "presence", "lung") is None


def test_text_up_to_the_last_closing_think_tag_is_reasoning():
    assert parse_answer("I count them, maybe 3.</think>\n\nTwo lesions.", "open", (), "count", "lung") == "2"
    assert parse_answer("No lesion is visible?</think> Yes.", "closed", (), "presence", "lung") == "yes"


def test_an_unknown_format_raises():
    with pytest.raises(ValueError, match="unknown question format"):
        parse_answer("yes", "boolean", (), "presence", "lung")
