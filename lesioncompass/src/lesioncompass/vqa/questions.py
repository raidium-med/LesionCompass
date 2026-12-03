"""The question families, each a program over one `Scene` (`scene.py`). Pure computation.

A family returns `Candidate`s that are already true and unambiguous, and counts in ``Context.rejected`` why
it left the others out. The rules every family follows (Sec. 3.3 of the paper):

- a lesion is designated ("the lesion in the left kidney") only when that description fits it alone, with
  no undecided lesion that could fit it too, in an organ whose lesions are all annotated (``scope``);
- an absence is asserted only in ``scope``, in a structure shown to be in view, with no lesion undecided;
- a multiple-choice question has exactly one true option, every other one decided false;
- a description never carries what the question asks: no region when asking where, no size noun when
  comparing sizes;
- no question gives or asks a size in millimetres.
"""

import random
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Callable, NamedTuple

from lesioncompass.vqa.scene import Anatomy, Lesion, Scene, in_organ, in_region, lesion_side, on_side, tally

SIDES = ("left", "right")
DISTANCE_ORDER = ("near", "medium", "far")
FINDING, FINDINGS = "lesion", "lesions"


@dataclass(frozen=True)
class VqaSettings:
    """`configs/vqa.yaml`, parsed: the vocabulary, the margins and the caps every family reads."""

    raw: dict[str, Any]

    @property
    def organs(self) -> dict[str, dict[str, Any]]:
        return self.raw["organs"]

    def part_noun(self, organ: str) -> str | None:
        """What one region of the organ is called in a question -- "lobe", "segment", "kidney" -- if any."""
        vocab = self.organs.get(organ, {})
        return vocab.get("part") or vocab.get("side_part")


@dataclass
class Candidate:
    """One question before its wording is drawn: what it asks, its true answer, and why it is true.

    ``answer`` is the canonical short answer -- ``yes`` / ``no``, a count, a region phrase, a side -- or,
    for a multiple-choice question, the correct option, which ``options`` holds first. ``answer_key`` picks
    the answer sentence template; ``template_group`` the question templates when a family has several kinds.

    The support is what answering needs to see: ``support_instances`` (``instance_ids`` when ``None``) and the
    structures the question names, ``support_structures`` -- what a benchmark checks against a model's view.
    """

    family: str
    format: str
    slots: dict[str, str]
    answer: str
    answer_key: str
    organ: str
    instance_ids: list[int]
    facts: dict[str, Any]
    options: list[str] | None = None
    polarity: str | None = None
    distance: str | None = None
    spacing_free: bool = True
    template_group: str | None = None
    support_structures: list[str] = field(default_factory=list)
    support_instances: list[int] | None = None
    tier: str = "main"


@dataclass
class Context:
    """What a family needs beside the scene: the anatomy, the settings, this dataset's scope, a seeded draw."""

    anatomy: Anatomy
    settings: VqaSettings
    scope: frozenset[str]
    rng: random.Random
    rejected: Counter = field(default_factory=Counter)

    def reject(self, family: str, reason: str) -> None:
        self.rejected[(family, reason)] += 1


class _CountTarget(NamedTuple):
    """A place a count is asked of: the organ it belongs to, its level and key, its words, which lesions it
    holds, and the structures showing it."""

    organ: str
    level: str
    target: str
    place: str
    finding: str
    predicate: Callable[[Lesion], bool | None]
    structures: list[str]


# -- shared helpers -----------------------------------------------------------------------------------


def _visible_any(scene: Scene, structures: list[str]) -> bool:
    return any(structure in scene.visible for structure in structures)


def _visible_all(scene: Scene, structures: list[str]) -> bool:
    return bool(structures) and all(structure in scene.visible for structure in structures)


def _organ_visible(ctx: Context, scene: Scene, organ: str) -> bool:
    vocab = ctx.settings.organs.get(organ, {})
    return _visible_any(scene, ctx.anatomy.organ_to_regions.get(organ, []) + list(vocab.get("visible_if_any", [])))


def _organ_lesions(scene: Scene, organ: str) -> list[Lesion]:
    return [lesion for lesion in scene.lesions_list if lesion.organ == organ]


def _true_ids(scene: Scene, predicate: Callable[[Lesion], bool | None]) -> list[int]:
    return [lesion.instance_id for lesion in scene.lesions_list if predicate(lesion) is True]


def _region_organs(ctx: Context) -> list[str]:
    """Organs whose regions questions may name: those with a part noun and regions in the build config."""
    return [
        organ
        for organ in ctx.settings.organs
        if ctx.settings.part_noun(organ) and organ in ctx.anatomy.organ_to_regions
    ]


def _organ_structures(ctx: Context, organ: str) -> list[str]:
    """The structures an organ is seen through: its regions, else those proving it is in view, else its name."""
    regions = ctx.anatomy.organ_to_regions.get(organ)
    return list(regions) if regions else list(ctx.settings.organs.get(organ, {}).get("visible_if_any") or [organ])


def _part_organs(ctx: Context) -> list[str]:
    """Organs divided into parts a question can list -- lobes, segments -- rather than two sides."""
    return [organ for organ in _region_organs(ctx) if ctx.settings.organs[organ].get("part")]


def _closest(distances: list[str]) -> str | None:
    return min(distances, key=DISTANCE_ORDER.index) if distances else None


def _presence_key(n_true: int, n_undecided: int, exhaustive: bool) -> str:
    """ "there are lesions" needs two; "there is a lesion" says one, so it needs the count to be known."""
    if n_true >= 2:
        return "positive_several"
    return "positive_one" if exhaustive and n_undecided == 0 else "positive"


def _pick_format(ctx: Context, formats: tuple[str, ...]) -> str:
    return formats[ctx.rng.randrange(len(formats))]


def _sample(ctx: Context, items: list[Any], k: int) -> list[Any]:
    return ctx.rng.sample(items, min(k, len(items)))


def _unique_location(lesion: Lesion, ctx: Context) -> str | None:
    """The one region a lesion lies in, when it is decided against every other region of its organ."""
    if len(lesion.regions) != 1 or lesion.outcome == "spread" or lesion.dropped:
        return None
    region = lesion.regions[0]
    others = [r for r in ctx.anatomy.organ_to_regions.get(lesion.organ, []) if r != region]
    if any(in_region(lesion, other, ctx.anatomy) is None for other in others):
        return None
    return region


# -- referents ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Referent:
    """A lesion and a description that designates it alone in the scan."""

    lesion: Lesion
    phrase: str


def lesion_referents(scene: Scene, ctx: Context) -> list[Referent]:
    """Per lesion of an organ in scope, its finest unique description: its region, else its side, else its organ.

    A description is unique when exactly one lesion fits it and none is undecided. None carries a size.
    """
    referents_list: list[Referent] = []
    for lesion in scene.lesions_list:
        if lesion.dropped or lesion.organ not in ctx.scope or lesion.organ not in ctx.settings.organs:
            continue
        vocab = ctx.settings.organs[lesion.organ]
        phrase = None
        if len(lesion.regions) == 1 and lesion.organ in _region_organs(ctx):
            region = lesion.regions[0]
            if tally(in_region(other, region, ctx.anatomy) for other in scene.lesions_list) == (1, 0):
                phrase = f"the {FINDING} in the {ctx.anatomy.region_phrase(region)}"
        side = lesion_side(lesion)
        if (
            phrase is None
            and side
            and "sides" in vocab
            and tally(on_side(other, lesion.organ, side) for other in scene.lesions_list) == (1, 0)
        ):
            phrase = f"the {FINDING} in {vocab['sides'][side]}"
        if phrase is None and tally(in_organ(other, lesion.organ) for other in scene.lesions_list) == (1, 0):
            phrase = f"the {vocab['adjective']} {FINDING}"
        if phrase is not None:
            referents_list.append(Referent(lesion, phrase))
    return referents_list


# -- families -------------------------------------------------------------------------------------------


def presence(scene: Scene, ctx: Context) -> list[Candidate]:
    """Closed: is there a lesion in an organ, on a side of it, in one of its regions."""
    candidates_list: list[Candidate] = []
    lesion_organs = {lesion.organ for lesion in scene.lesions_list}
    for organ, vocab in ctx.settings.organs.items():
        if organ not in lesion_organs and organ not in ctx.scope:
            continue
        organ_true = _true_ids(scene, lambda lesion, o=organ: in_organ(lesion, o))
        region_to_values = {
            region: {in_region(lesion, region, ctx.anatomy) for lesion in scene.lesions_list}
            for region in ctx.anatomy.organ_to_regions.get(organ, [])
        }
        # Where the organ's lesions lie, or may lie when none is decided to a region (a spread or dropped one).
        lesion_regions = {region for region, values in region_to_values.items() if True in values} or {
            region for region, values in region_to_values.items() if None in values
        }
        statuses = [
            ("organ", vocab["name"], organ, lambda lesion, o=organ: in_organ(lesion, o), _organ_structures(ctx, organ))
        ]
        if "sides" in vocab and any(len(ctx.anatomy.side_regions(organ, side)) > 1 for side in SIDES):
            for side in SIDES:
                predicate = lambda lesion, o=organ, s=side: on_side(lesion, o, s)  # noqa: E731
                statuses.append(("side", vocab["sides"][side], side, predicate, ctx.anatomy.side_regions(organ, side)))
        if organ in _region_organs(ctx):
            for region in ctx.anatomy.organ_to_regions[organ]:
                place = f"the {ctx.anatomy.region_phrase(region)}"
                predicate = lambda lesion, r=region: in_region(lesion, r, ctx.anatomy)  # noqa: E731
                statuses.append(("region", place, region, predicate, [region]))
        for level, place, target, predicate, structures in statuses:
            n_true, n_undecided = tally(predicate(lesion) for lesion in scene.lesions_list)
            if level == "organ":
                visible = _organ_visible(ctx, scene, organ)
                distance = "far"
            elif level == "side":
                visible = _visible_any(scene, ctx.anatomy.side_regions(organ, target))
                distance = "medium" if organ_true else "far"
            else:
                visible = target in scene.visible
                if not organ_true:
                    distance = "far"
                else:
                    distance = ctx.anatomy.distance(target, lesion_regions) if lesion_regions else "medium"
            candidate = _closed_presence(
                ctx, "presence", organ, place, FINDING, FINDINGS, (n_true, n_undecided), visible, distance
            )
            if candidate is not None:
                candidate.instance_ids = _true_ids(scene, predicate)
                candidate.facts = {"level": level, "target": target}
                candidate.support_structures = list(structures)
                candidates_list.append(candidate)
    return candidates_list


def _closed_presence(
    ctx: Context,
    family: str,
    organ: str,
    place: str,
    finding: str,
    findings: str,
    counts: tuple[int, int],
    visible: bool,
    distance: str,
) -> Candidate | None:
    n_true, n_undecided = counts
    slots = {"finding": finding, "findings": findings, "place": place}
    if n_true:
        key = _presence_key(n_true, n_undecided, organ in ctx.scope)
        return Candidate(family, "closed", slots, "yes", key, organ, [], {}, polarity="positive")
    for failed, reason in (
        (n_undecided, "undecided"),
        (organ not in ctx.scope, "out_of_scope"),
        (not visible, "not_visible"),
    ):
        if failed:
            ctx.reject(family, reason)
            return None
    return Candidate(family, "closed", slots, "no", "negative", organ, [], {}, polarity="negative", distance=distance)


def _region_status(scene: Scene, ctx: Context, organ: str) -> tuple[list[str], list[str]]:
    """An organ's regions holding a lesion, and those decided free of one and in view."""
    positives, negatives = [], []
    for region in ctx.anatomy.organ_to_regions[organ]:
        n_true, n_undecided = tally(in_region(lesion, region, ctx.anatomy) for lesion in scene.lesions_list)
        if n_true:
            positives.append(region)
        elif not n_undecided and region in scene.visible:
            negatives.append(region)
    return positives, negatives


def region_choice(scene: Scene, ctx: Context) -> list[Candidate]:
    """MCQ: which of these regions holds a lesion -- one that does, the others decided free of one."""
    candidates_list: list[Candidate] = []
    for organ in _part_organs(ctx):
        if organ not in ctx.scope or not _organ_lesions(scene, organ):
            continue
        positives, negatives = _region_status(scene, ctx, organ)
        if not positives or len(negatives) < 2:
            ctx.reject("region_choice", "too_few_options")
            continue
        answer = ctx.rng.choice(positives)
        distractors = _sample(ctx, negatives, ctx.settings.raw["mcq_options"] - 1)
        candidates_list.append(_region_mcq(ctx, "region_choice", organ, answer, distractors, scene, answer))
    return candidates_list


def absence_choice(scene: Scene, ctx: Context) -> list[Candidate]:
    """MCQ: which of these regions holds no lesion -- one decided free of one, the others holding one."""
    candidates_list: list[Candidate] = []
    for organ in _part_organs(ctx):
        if organ not in ctx.scope or not _organ_lesions(scene, organ):
            continue
        positives, negatives = _region_status(scene, ctx, organ)
        if not negatives or len(positives) < 2:
            ctx.reject("absence_choice", "too_few_options")
            continue
        answer = ctx.rng.choice(negatives)
        distractors = _sample(ctx, positives, ctx.settings.raw["mcq_options"] - 1)
        candidate = _region_mcq(ctx, "absence_choice", organ, answer, distractors, scene, None)
        candidate.support_instances = _true_ids(
            scene, lambda lesion: any(in_region(lesion, region, ctx.anatomy) for region in distractors)
        )
        candidates_list.append(candidate)
    return candidates_list


def _region_mcq(
    ctx: Context,
    family: str,
    organ: str,
    answer: str,
    distractors: list[str],
    scene: Scene,
    holding: str | None,
) -> Candidate:
    vocab = ctx.settings.organs[organ]
    part = ctx.settings.part_noun(organ)
    slots = {"finding": FINDING, "findings": FINDINGS, "part": part, "parts": vocab.get("parts", f"{part}s")}
    options = [ctx.anatomy.region_phrase(region) for region in [answer, *distractors]]
    ids = _true_ids(scene, lambda lesion: in_region(lesion, holding, ctx.anatomy)) if holding else []
    distance = _closest([ctx.anatomy.distance(region, [answer]) for region in distractors])
    facts = {"answer_region": answer, "distractor_regions": distractors}
    candidate = Candidate(
        family, "mcq", slots, options[0], "mcq", organ, ids, facts, options=options, distance=distance
    )
    candidate.support_structures = [answer, *distractors]
    return candidate


def organ_choice(scene: Scene, ctx: Context) -> list[Candidate]:
    """MCQ: which of these organs holds a lesion -- one that does, the others in scope, in view, free of one."""
    positives, negatives = [], []
    for organ in ctx.settings.organs:
        n_true, n_undecided = tally(in_organ(lesion, organ) for lesion in scene.lesions_list)
        if n_true:
            positives.append(organ)
        elif not n_undecided and organ in ctx.scope and _organ_visible(ctx, scene, organ):
            negatives.append(organ)
    if not positives or not negatives:
        ctx.reject("organ_choice", "too_few_options")
        return []
    answer = ctx.rng.choice(positives)
    distractors = _sample(ctx, negatives, ctx.settings.raw["mcq_options"] - 1)
    options = [ctx.settings.organs[organ]["option"] for organ in [answer, *distractors]]
    ids = _true_ids(scene, lambda lesion: in_organ(lesion, answer))
    facts = {"answer_organ": answer, "distractor_organs": distractors}
    slots = {"finding": FINDING, "findings": FINDINGS}
    candidate = Candidate(
        "organ_choice", "mcq", slots, options[0], "mcq", answer, ids, facts, options=options, distance="far"
    )
    candidate.support_structures = [s for organ in [answer, *distractors] for s in _organ_structures(ctx, organ)]
    return [candidate]


def count(scene: Scene, ctx: Context) -> list[Candidate]:
    """How many lesions in an organ, a side or a region.

    Only where every lesion is decided, in scope, from one up to ``max_count``: the instances come from
    connected components, which merge touching lesions, so a high count is not one a reader would agree on.
    A multiple choice draws its other options at random over that same range, so they say nothing of the
    answer -- the nearest counts would leave the largest option never right -- and from a generator of its
    own, so they never shift the scan's other draws.
    """
    targets: list[_CountTarget] = []
    for organ, vocab in ctx.settings.organs.items():
        if organ not in ctx.scope:
            continue
        predicate = lambda lesion, o=organ: in_organ(lesion, o)  # noqa: E731
        structures = _organ_structures(ctx, organ)
        targets.append(_CountTarget(organ, "organ", organ, vocab["name"], FINDING, predicate, structures))
        for side in SIDES if "sides" in vocab else ():
            if len(ctx.anatomy.side_regions(organ, side)) > 1:
                predicate = lambda lesion, o=organ, s=side: on_side(lesion, o, s)  # noqa: E731
                structures = ctx.anatomy.side_regions(organ, side)
                targets.append(_CountTarget(organ, "side", side, vocab["sides"][side], FINDING, predicate, structures))
        if organ in _region_organs(ctx):
            for region in ctx.anatomy.organ_to_regions[organ]:
                place = f"the {ctx.anatomy.region_phrase(region)}"
                predicate = lambda lesion, r=region: in_region(lesion, r, ctx.anatomy)  # noqa: E731
                targets.append(_CountTarget(organ, "region", region, place, FINDING, predicate, [region]))

    candidates_list: list[Candidate] = []
    max_count = ctx.settings.raw["max_count"]
    for organ, level, target, place, finding, predicate, structures in targets:
        n_true, n_undecided = tally(predicate(lesion) for lesion in scene.lesions_list)
        if not n_true:
            continue
        if n_undecided or n_true > max_count:
            ctx.reject("count", "undecided" if n_undecided else "too_many")
            continue
        findings = f"{finding}es" if finding.endswith("s") else f"{finding}s"
        slots = {"finding": finding, "findings": findings, "place": place}
        answer_format = _pick_format(ctx, ("open", "mcq"))
        options = None
        if answer_format == "mcq":
            draw = random.Random(f"{ctx.settings.raw['seed']}:{scene.sample_uuid}:count:{organ}:{level}:{target}")
            values = [k for k in range(1, max_count + 1) if k != n_true]
            others = draw.sample(values, min(len(values), ctx.settings.raw["mcq_options"] - 1))
            options = [str(n_true)] + [str(k) for k in sorted(others)]
        key = "one" if n_true == 1 else "several"
        ids = _true_ids(scene, predicate)
        facts = {"level": level, "target": target, "count": n_true}
        candidate = Candidate("count", answer_format, slots, str(n_true), key, organ, ids, facts, options=options)
        candidate.support_structures = list(structures)
        candidates_list.append(candidate)
    return candidates_list


def _where_candidate(ctx: Context, scene: Scene, family: str, lesion: Lesion, region: str) -> Candidate | None:
    """Open or MCQ: the region a designated lesion lies in; distractors are regions decided free of it, in view."""
    organ = lesion.organ
    vocab = ctx.settings.organs[organ]
    part = ctx.settings.part_noun(organ)
    others = [
        r
        for r in ctx.anatomy.organ_to_regions[organ]
        if r != region and r in scene.visible and in_region(lesion, r, ctx.anatomy) is False
    ]
    slots = {"finding": FINDING, "part": part, "organ": vocab["name"], "adjective": vocab["adjective"]}
    answer = ctx.anatomy.region_phrase(region)
    answer_format = _pick_format(ctx, ("open", "mcq"))
    options, distance, distractors = None, None, []
    if answer_format == "mcq":
        if len(others) < 2:
            ctx.reject(family, "too_few_options")
            return None
        distractors = _sample(ctx, others, ctx.settings.raw["mcq_options"] - 1)
        options = [answer] + [ctx.anatomy.region_phrase(r) for r in distractors]
        distance = _closest([ctx.anatomy.distance(r, [region]) for r in distractors])
    facts = {"region": region}
    candidate = Candidate(
        family, answer_format, slots, answer, "open", organ, [lesion.instance_id], facts, options, distance=distance
    )
    candidate.support_structures = [region, *distractors]
    return candidate


def location(scene: Scene, ctx: Context) -> list[Candidate]:
    """Where is the organ's lesion: only when the organ holds exactly one, decided, in a single region."""
    candidates_list: list[Candidate] = []
    for organ in _part_organs(ctx):
        if organ not in ctx.scope:
            continue
        n_true, n_undecided = tally(in_organ(lesion, organ) for lesion in scene.lesions_list)
        if n_true != 1 or n_undecided:
            if n_true:
                ctx.reject("location", "not_unique")
            continue
        lesion = next(lesion for lesion in scene.lesions_list if in_organ(lesion, organ) is True)
        region = _unique_location(lesion, ctx)
        if region is None:
            ctx.reject("location", "straddling")
            continue
        candidate = _where_candidate(ctx, scene, "location", lesion, region)
        if candidate is not None:
            candidates_list.append(candidate)
    return candidates_list


def _clearly_larger(big: Lesion, small: Lesion, ctx: Context) -> bool:
    """Both measures agree, each with its margin: voxels (spacing-free) and the longest axis (what a reader sees)."""
    margins = ctx.settings.raw["compare"]
    if not small.n_voxels or big.longest_axis_mm is None or small.longest_axis_mm is None:
        return False
    return (
        big.n_voxels >= margins["volume_ratio"] * small.n_voxels
        and big.longest_axis_mm - small.longest_axis_mm >= margins["axis_gap_mm"]
    )


def largest(scene: Scene, ctx: Context) -> list[Candidate]:
    """Where is the organ's largest lesion: only when it is clearly larger than each of the others -- the second
    by voxels may not be the longest -- and lies in a single region."""
    candidates_list: list[Candidate] = []
    for organ in _region_organs(ctx):
        if organ not in ctx.scope:
            continue
        n_true, n_undecided = tally(in_organ(lesion, organ) for lesion in scene.lesions_list)
        if n_true < 2:
            continue
        if n_undecided:
            ctx.reject("largest", "undecided")
            continue
        ranked = sorted(
            (lesion for lesion in scene.lesions_list if in_organ(lesion, organ)), key=lambda lesion: -lesion.n_voxels
        )
        if not all(_clearly_larger(ranked[0], other, ctx) for other in ranked[1:]):
            ctx.reject("largest", "margin")
            continue
        region = _unique_location(ranked[0], ctx)
        if region is None:
            ctx.reject("largest", "straddling")
            continue
        candidate = _where_candidate(ctx, scene, "largest", ranked[0], region)
        if candidate is not None:
            candidates_list.append(candidate)
    return candidates_list


def laterality(scene: Scene, ctx: Context) -> list[Candidate]:
    """Left, right or both, for a paired organ in scope whose every lesion lies decidedly on one side. A lesion
    that may belong to the organ without a decided side withholds the question, one lying beyond another organ
    and reaching this one included."""
    candidates_list: list[Candidate] = []
    for organ, vocab in ctx.settings.organs.items():
        if "sides" not in vocab or organ not in ctx.scope:
            continue
        if any(
            in_organ(lesion, organ) is None or any(on_side(lesion, organ, side) is None for side in SIDES)
            for lesion in scene.lesions_list
        ):
            ctx.reject("laterality", "undecided")
            continue
        ids = _true_ids(scene, lambda lesion, o=organ: any(on_side(lesion, o, side) for side in SIDES))
        if not ids:
            continue
        sides = [side for side in SIDES if any(on_side(lesion, organ, side) for lesion in scene.lesions_list)]
        answer = "both" if len(sides) == 2 else sides[0]
        if answer != "both":
            other = "right" if answer == "left" else "left"
            if not _visible_any(scene, ctx.anatomy.side_regions(organ, other)):
                ctx.reject("laterality", "not_visible")
                continue
        plural = len(ids) > 1
        slots = {
            "adjective": vocab["adjective"],
            "finding_n": FINDINGS if plural else FINDING,
            "is_are": "are" if plural else "is",
            "side_part": vocab.get("side_part", organ),
            "answer_phrase": vocab["sides"][answer],
        }
        answer_format = _pick_format(ctx, ("open", "mcq"))
        options = None
        if answer_format == "mcq":
            # One lesion cannot be on both sides: offering "both" would be a distractor ruled out by the wording.
            choices = ("left", "right", "both") if plural else SIDES
            options = [vocab["sides"][answer]] + [vocab["sides"][s] for s in choices if s != answer]
        candidate = Candidate(
            "laterality", answer_format, slots, answer, "open", organ, ids, {"sides": answer}, options
        )
        candidate.support_structures = list(ctx.anatomy.organ_to_regions.get(organ, []))
        candidates_list.append(candidate)
    return candidates_list


def size_compare(scene: Scene, ctx: Context) -> list[Candidate]:
    """Which of two designated lesions is larger, when it clearly is."""
    candidates_list: list[Candidate] = []
    for a, b in combinations(lesion_referents(scene, ctx), 2):
        if _clearly_larger(a.lesion, b.lesion, ctx):
            big, small = a, b
        elif _clearly_larger(b.lesion, a.lesion, ctx):
            big, small = b, a
        else:
            ctx.reject("size_compare", "margin")
            continue
        first, second = (big, small) if ctx.rng.random() < 0.5 else (small, big)
        slots = {"first": first.phrase, "second": second.phrase}
        ids = [big.lesion.instance_id, small.lesion.instance_id]
        facts = {"larger": big.lesion.instance_id, "smaller": small.lesion.instance_id}
        facts["referents"] = {"larger": big.phrase, "smaller": small.phrase}
        organ = big.lesion.organ if big.lesion.organ == small.lesion.organ else "mixed"
        if _pick_format(ctx, ("closed", "mcq")) == "closed":
            answer, key, polarity = ("yes", "positive", "positive") if first is big else ("no", "negative", "negative")
            candidates_list.append(
                Candidate("size_compare", "closed", slots, answer, key, organ, ids, facts, polarity=polarity)
            )
        else:
            options = [big.phrase, small.phrase]
            candidates_list.append(
                Candidate("size_compare", "mcq", slots, big.phrase, "mcq", organ, ids, facts, options=options)
            )
    return candidates_list


def relative_position(scene: Scene, ctx: Context) -> list[Candidate]:
    """Closed: is a designated lesion subpleural, central, in the apical part of its lobe, at the hepatic dome.

    The words and their undecided bands are the build's (`AnatomyProfile.relative_words`); a word in its band
    gives no question. A term with two words (upper / lower) asks the other one as its negative.
    """
    candidates_list: list[Candidate] = []
    for referent in lesion_referents(scene, ctx):
        lesion = referent.lesion
        profile = ctx.anatomy.profile(lesion.organ)
        part = ctx.settings.organs[lesion.organ].get("part")
        if not profile.emits_relative or not part or not lesion.geometry or len(lesion.regions) != 1:
            continue
        if not referent.phrase.endswith(f"the {ctx.anatomy.region_phrase(lesion.regions[0])}"):
            continue  # the lesion is designated by its region only: "the lesion in the right upper lobe"
        words = profile.relative_words(lesion.geometry, lesion.regions)
        for term in profile.RELATIVE_TERMS:
            if term.only_in is not None and not set(lesion.regions) <= term.only_in:
                continue  # "is the lesion in segment V at the hepatic dome?" is answered by the segment alone
            word = words.get(term.name)
            if word is None:
                ctx.reject("relative_position", "undecided")
                continue
            poles = [pole(lesion.regions) if callable(pole) else pole for pole in (term.below, term.above)]
            poles = [pole for pole in poles if pole]
            asked_list = [(word, True)] if word else []
            asked_list += [(pole, False) for pole in poles if pole != word]
            group = "dome" if term.name == "dome" else "depth" if term.depth else "part"
            for asked, holds in asked_list:
                slots = {"referent": referent.phrase, "word": asked, "part": part}
                answer, polarity = ("yes", "positive") if holds else ("no", "negative")
                facts = {"term": term.name, "word": word or None, "asked": asked, "referent": referent.phrase}
                candidates_list.append(
                    Candidate(
                        "relative_position",
                        "closed",
                        slots,
                        answer,
                        f"{group}_{polarity}",
                        lesion.organ,
                        [lesion.instance_id],
                        facts,
                        polarity=polarity,
                        spacing_free=False,
                        template_group=group,
                        support_structures=[lesion.regions[0]],
                    )
                )
    return candidates_list


def _within(size_mm: float, bounds: list[float | None]) -> bool:
    low, high = bounds
    return (low is None or size_mm >= low) and (high is None or size_mm <= high)


def size_category(scene: Scene, ctx: Context) -> list[Candidate]:
    """Closed: is a designated lesion small, large, subcentimeter -- the words reports use, never in their band."""
    candidates_list: list[Candidate] = []
    for referent in lesion_referents(scene, ctx):
        size = referent.lesion.longest_axis_mm
        for word, bounds in ctx.settings.raw.get("size_words", {}).get(referent.lesion.organ, {}).items():
            if size is None or not (_within(size, bounds["holds"]) or _within(size, bounds["fails"])):
                ctx.reject("size_category", "band")
                continue
            holds = _within(size, bounds["holds"])
            answer, polarity = ("yes", "positive") if holds else ("no", "negative")
            slots = {"referent": referent.phrase, "word": word}
            facts = {"word": word, "longest_axis_mm": size, "referent": referent.phrase}
            candidates_list.append(
                Candidate(
                    "size_category",
                    "closed",
                    slots,
                    answer,
                    polarity,
                    referent.lesion.organ,
                    [referent.lesion.instance_id],
                    facts,
                    polarity=polarity,
                    spacing_free=False,
                )
            )
    return candidates_list


# -- the simple tier ----------------------------------------------------------------------------------


@dataclass
class SimpleBundle:
    """A scan's simple-tier questions before the counterparts of its absence and its choice are picked, dataset
    wide: per place that may stand against the lesion's, the matching absence, and per organ the matching
    two-option choice."""

    sample_uuid: str
    split: str
    positive: Candidate
    place_to_negative: dict[str, Candidate]
    organ_to_choice: dict[str, Candidate]
    side: Candidate | None
    band: str


def _simple_presence(
    place: str, polarity: str, organ: str, ids: list[int], target: str, level: str, structures: list[str]
) -> Candidate:
    answer = "yes" if polarity == "positive" else "no"
    distance = None if polarity == "positive" else "far" if level == "organ" else "medium"
    facts = {"level": level, "target": target}
    candidate = Candidate(
        "presence",
        "closed",
        {"place": place},
        answer,
        polarity,
        organ,
        ids,
        facts,
        polarity=polarity,
        distance=distance,
        tier="simple",
    )
    candidate.support_structures = list(structures)
    return candidate


def simple_bundle(scene: Scene, ctx: Context) -> SimpleBundle | None:
    """The simple tier of a scan holding one instance only: a decided lesion, at least `simple.min_axis_mm` of its
    organ, in an organ in scope -- so seen whole. Its presence is set against an organ seen clear -- the
    matching absence and a two-option choice --, else against its organ's other side; its side is asked."""
    if scene.n_instances != 1 or len(scene.lesions_list) != 1:
        return None
    (lesion,) = scene.lesions_list
    organ, vocab = lesion.organ, ctx.settings.organs.get(lesion.organ)
    sizes = ctx.settings.raw["simple"]["min_axis_mm"]
    if vocab is None or organ not in ctx.scope or in_organ(lesion, organ) is not True or lesion.outcome == "spread":
        return None
    if (lesion.longest_axis_mm or 0.0) < sizes.get(organ, sizes["default"]):
        return None
    ids = [lesion.instance_id]
    side = lesion_side(lesion) if "sides" in vocab else None
    other_side = next(s for s in SIDES if s != side) if side else None
    decided_side = (
        side is not None and on_side(lesion, organ, side) is True and on_side(lesion, organ, other_side) is False
    )
    others = [
        other
        for other in sorted(ctx.scope)
        if other != organ
        and other in ctx.settings.organs
        and _organ_visible(ctx, scene, other)
        and in_organ(lesion, other) is False
    ]
    organ_choice = {}
    if others:
        positive = _simple_presence(
            vocab["name"], "positive", organ, ids, organ, "organ", _organ_structures(ctx, organ)
        )
        negatives = {
            other: _simple_presence(
                ctx.settings.organs[other]["name"], "negative", other, [], other, "organ", _organ_structures(ctx, other)
            )
            for other in others
        }
        for other in others:
            options = [vocab["option"], ctx.settings.organs[other]["option"]]
            facts = {"answer_organ": organ, "distractor_organs": [other]}
            choice = Candidate(
                "organ_choice",
                "mcq",
                {},
                options[0],
                "mcq",
                organ,
                ids,
                facts,
                options=options,
                distance="far",
                tier="simple",
            )
            choice.support_structures = _organ_structures(ctx, organ) + _organ_structures(ctx, other)
            organ_choice[other] = choice
    elif decided_side and _visible_any(scene, ctx.anatomy.side_regions(organ, other_side)):
        positive = _simple_presence(
            vocab["sides"][side], "positive", organ, ids, side, "side", ctx.anatomy.side_regions(organ, side)
        )
        negatives = {
            other_side: _simple_presence(
                vocab["sides"][other_side],
                "negative",
                organ,
                [],
                other_side,
                "side",
                ctx.anatomy.side_regions(organ, other_side),
            )
        }
    else:
        return None
    side_choice = None
    if decided_side:
        options = [vocab["sides"][side], vocab["sides"][other_side]]
        side_choice = Candidate(
            "laterality", "mcq", {}, options[0], "mcq", organ, ids, {"side": side}, options=options, tier="simple"
        )
        side_choice.support_structures = list(ctx.anatomy.organ_to_regions.get(organ, []))
    thick = scene.spacing and max(scene.spacing) > ctx.settings.raw["simple"]["thick_slice_mm"]
    band = "thick" if thick else "thin"
    for candidate in [positive, *negatives.values(), *organ_choice.values(), *filter(None, [side_choice])]:
        candidate.facts["slice_band"] = band
    return SimpleBundle(scene.sample_uuid, scene.split, positive, negatives, organ_choice, side_choice, band)


FAMILIES: dict[str, Callable[[Scene, Context], list[Candidate]]] = {
    "presence": presence,
    "region_choice": region_choice,
    "absence_choice": absence_choice,
    "organ_choice": organ_choice,
    "count": count,
    "location": location,
    "largest": largest,
    "laterality": laterality,
    "size_compare": size_compare,
    "relative_position": relative_position,
    "size_category": size_category,
}
