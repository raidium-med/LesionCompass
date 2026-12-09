"""The questions of a dataset, from the lesion records of its scans and their anatomy masks.

The families themselves are `questions.py`; this module draws their wording, balances them and lays them out per
scan. Every draw is seeded by the scan's id, and scans are read in id order: the same records and settings give the
same questions. Across a split nothing is drawn: what the balance keeps, and the letter of each multiple choice,
follow a hash of the question, so a change in a few scans leaves most of the others' questions as they were; a
share cap (`_over_share`) and the simple tier's counterparts, picked scan after scan (`_choose_simple`), may move
more of them.
"""

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from itertools import zip_longest
from pathlib import Path
from typing import Any

import yaml

from lesioncompass.config import CONFIGS_DIR
from lesioncompass.source import label_path
from lesioncompass.vqa.questions import FAMILIES, Candidate, Context, SimpleBundle, VqaSettings, simple_bundle
from lesioncompass.vqa.scene import (
    Anatomy,
    AnatomyView,
    Box,
    Scene,
    apart,
    read_anatomy_view,
    read_source_boxes,
    touches_edge,
    union_box,
)

LETTERS = "ABCDEFGH"
# Families whose answer is one of many values: none may dominate a split (`max_answer_share`).
CATEGORICAL_FAMILIES = frozenset(
    {"region_choice", "absence_choice", "organ_choice", "count", "location", "largest", "laterality"}
)


def load_settings() -> VqaSettings:
    return VqaSettings(yaml.safe_load((CONFIGS_DIR / "vqa.yaml").read_text()))


@dataclass
class _Item:
    """A selected candidate and where it comes from."""

    scan_id: str
    split: str
    candidate: Candidate


# -- visibility ---------------------------------------------------------------------------------------


def _anatomy_view(
    scan_id: str,
    source_labels: frozenset[str],
    anatomy_dir: Path,
    source_dir: Path,
    region_to_index: dict[str, int],
    min_mm3: float,
) -> AnatomyView | None:
    """The anatomy mask's view, with the boxes of the source labels it lacks read from the source's masks."""
    view = read_anatomy_view(anatomy_dir / f"{scan_id}.nii.gz", region_to_index, min_mm3)
    missing_list = sorted(source_labels - set(view.structure_to_box)) if view is not None else []
    if not missing_list:
        return view
    label_to_path = {label: label_path(source_dir, scan_id, label) for label in missing_list}
    label_to_box = read_source_boxes(label_to_path, view.shape)
    return AnatomyView(view.shape, view.spacing, {**view.structure_to_box, **label_to_box})


def attach_visibility(
    scenes: dict[str, Scene],
    anatomy_dir: Path,
    source_dir: Path,
    scan_to_source_labels: dict[str, frozenset[str]],
    region_to_index: dict[str, int],
    settings: VqaSettings,
    workers: int,
) -> None:
    """What each scene shows: the regions of its anatomy mask, and the source labels proving a structure in view."""
    scan_ids_list = list(scenes)
    labels_list = [scan_to_source_labels.get(scan_id, frozenset()) for scan_id in scan_ids_list]
    reader = partial(
        _anatomy_view,
        anatomy_dir=anatomy_dir,
        source_dir=source_dir,
        region_to_index=region_to_index,
        min_mm3=settings.raw["min_visible_mm3"],
    )
    if workers > 1:
        with ProcessPoolExecutor(workers) as executor:
            views_list = list(executor.map(reader, scan_ids_list, labels_list, chunksize=8))
    else:
        views_list = [reader(scan_id, labels) for scan_id, labels in zip(scan_ids_list, labels_list)]
    missing_list = [scan_id for scan_id, view in zip(scan_ids_list, views_list) if view is None]
    if missing_list:
        raise FileNotFoundError(
            f"{len(missing_list)} scans have no anatomy mask in {anatomy_dir} (e.g. {', '.join(missing_list[:3])}), "
            "so none of their structures can be shown in view"
        )
    for scan_id, view in zip(scan_ids_list, views_list):
        scene = scenes[scan_id]
        scene.structure_to_box, scene.shape, scene.spacing = view.structure_to_box, view.shape, view.spacing
        scene.visible = frozenset(scene.structure_to_box) | scan_to_source_labels.get(scan_id, frozenset())


# -- selection ----------------------------------------------------------------------------------------


def _select_for_scan(candidates_list: list[Candidate], settings: VqaSettings, rng: random.Random) -> list[Candidate]:
    """Per family, up to its cap -- alternating positive and negative answers for a closed one -- then the
    scan's cap, taken in turn across families."""
    family_to_cap = settings.raw["max_per_family"]
    family_to_kept: dict[str, list[Candidate]] = {}
    for family in FAMILIES:
        own_list = [candidate for candidate in candidates_list if candidate.family == family]
        rng.shuffle(own_list)
        positives_list = [c for c in own_list if c.polarity == "positive"]
        negatives_list = [c for c in own_list if c.polarity == "negative"]
        others_list = [c for c in own_list if c.polarity is None]
        interleaved_list = [c for pair in zip(positives_list, negatives_list) for c in pair]
        rest_list = positives_list[len(negatives_list) :] + negatives_list[len(positives_list) :]
        family_to_kept[family] = (interleaved_list + others_list + rest_list)[: family_to_cap.get(family, 0)]
    in_turn_list = [c for rank in zip_longest(*family_to_kept.values()) for c in rank if c is not None]
    return in_turn_list[: settings.raw["max_per_sample"]]


def _balance_key(candidate: Candidate) -> str:
    """What a question asks, short of the scan: the unit its answers are balanced over.

    Balancing a whole family is not enough -- "is there a lesion in the lungs?" is always yes on a lung
    dataset, "is the lesion central?" mostly no -- so a closed question is balanced per place, per word asked;
    a categorical answer per organ.
    """
    facts = candidate.facts
    if candidate.family == "presence":
        return f"{facts['level']}:{facts['target']}"
    if candidate.family == "relative_position":
        return f"{candidate.template_group}:{facts['asked']}"
    if candidate.family == "size_category":
        return f"{candidate.organ}:{facts['word']}"
    if candidate.family in CATEGORICAL_FAMILIES and candidate.family != "organ_choice":  # there the organ is the answer
        return candidate.organ
    return ""


def _rank(item: _Item, seed: int, salt: str) -> int:
    """A number drawn from what the question asks and answers -- its scan, family, answer, facts and options,
    never its wording nor its place among the others -- so every version keeping the question gives it the same."""
    c = item.candidate
    asked = [item.scan_id, c.tier, c.family, c.format, c.template_group, c.organ, c.answer, c.instance_ids]
    text = f"{seed}:{salt}:{json.dumps([*asked, c.facts, c.options], sort_keys=True)}"
    return int(hashlib.sha256(text.encode()).hexdigest(), 16)


def _balance(items_list: list[_Item], settings: VqaSettings) -> list[_Item]:
    """Across a split: as many yes as no per closed question kind, and no categorical answer above its share.

    A cut keeps the first questions by `_rank` rather than a draw over the group: in a yes / no cut, a question
    more or less changes the fate of one other at most, where a draw would reshuffle the whole group; in a share
    cut (`_over_share`), it may change a few."""
    seed = settings.raw["seed"]
    group_to_items: dict[tuple[str, str, str], list[_Item]] = defaultdict(list)
    for item in items_list:
        group_to_items[(item.split, item.candidate.family, _balance_key(item.candidate))].append(item)
    to_drop_list: list[_Item] = []
    for (_, family, _), group_list in group_to_items.items():
        ranked_list = sorted(group_list, key=lambda item: _rank(item, seed, "balance"))
        closed_list = [item for item in ranked_list if item.candidate.format == "closed"]
        if closed_list:
            answer_to_items = {a: [i for i in closed_list if i.candidate.answer == a] for a in ("yes", "no")}
            floor = min(len(v) for v in answer_to_items.values())
            for same_answer_list in answer_to_items.values():
                to_drop_list += same_answer_list[floor:]
        if family in CATEGORICAL_FAMILIES:
            to_drop_list += _over_share(ranked_list, settings.raw["max_answer_share"])
    dropped_ids = {id(item) for item in to_drop_list}
    return [item for item in items_list if id(item) not in dropped_ids]


def _over_share(ranked_list: list[_Item], max_share: float) -> list[_Item]:
    """The items to drop so that no answer exceeds its share of the group; all of them if it has one answer.

    The share is ``max_share``, or 1.5 times the uniform share when there are few answers: left / right at
    47 % each beside a rare "both" is no prior to exploit, and a 40 % cap there would drop nearly everything.
    The counts are cut to the highest common level that keeps every answer under the share, each answer
    keeping its first items: the group comes ranked.
    """
    answer_to_items: dict[str, list[_Item]] = defaultdict(list)
    for item in ranked_list:
        answer_to_items[item.candidate.answer].append(item)
    if len(answer_to_items) == 1:
        return list(ranked_list)
    share = max(max_share, 1.5 / len(answer_to_items))
    answer_to_size = {answer: len(items) for answer, items in answer_to_items.items()}
    level = next(
        level
        for level in range(max(answer_to_size.values()), -1, -1)
        if level <= share * sum(min(size, level) for size in answer_to_size.values())
    )
    return [item for same_answer_list in answer_to_items.values() for item in same_answer_list[level:]]


# -- wording ------------------------------------------------------------------------------------------


class _TemplateDeck:
    """Template indices drawn without replacement per scan and kind, so a scan repeats a wording only once it
    has used them all. Each kind draws from its own generator: a question of one kind more or less leaves
    the wordings of the others as they were."""

    def __init__(self, seed: int, scan_id: str) -> None:
        self.prefix = f"{seed}:{scan_id}:templates"
        self.kind_to_rng: dict[tuple[str, ...], random.Random] = {}
        self.kind_to_left: dict[tuple[str, ...], list[int]] = {}

    def draw(self, kind: tuple[str, ...], n: int) -> int:
        left_list = self.kind_to_left.get(kind)
        if not left_list:
            rng = self.kind_to_rng.setdefault(kind, random.Random(f"{self.prefix}:{':'.join(kind)}"))
            left_list = list(range(n))
            rng.shuffle(left_list)
            self.kind_to_left[kind] = left_list
        return left_list.pop()


def _render(
    item: _Item,
    settings: VqaSettings,
    deck: _TemplateDeck,
    position: int | None,
    index: int,
    taken: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """A question as `build` and the short subset read it; its wording is never one of ``taken``."""
    candidate = item.candidate
    templates = settings.raw["simple"]["templates"] if candidate.tier == "simple" else settings.raw["templates"]
    questions = templates[candidate.family][candidate.format]["questions"]
    questions_list = questions[candidate.template_group] if isinstance(questions, dict) else questions
    tier = "simple" if candidate.tier == "simple" else ""
    kind = (tier, candidate.family, candidate.format, candidate.template_group or "")
    for _ in range(2 * len(questions_list) + 1):
        question = questions_list[deck.draw(kind, len(questions_list))].format(**candidate.slots)
        if question not in taken:
            break
    options_list, answer_index, answer = None, None, candidate.answer
    if candidate.format == "mcq":
        distractors_list = list(candidate.options[1:])
        random.Random(_rank(item, settings.raw["seed"], "wording")).shuffle(distractors_list)
        options_list = distractors_list[:position] + [candidate.options[0]] + distractors_list[position:]
        answer_index, answer = position, LETTERS[position]
        question += "".join(f"\n{LETTERS[i]}. {option}" for i, option in enumerate(options_list))
    support_list = candidate.instance_ids if candidate.support_instances is None else candidate.support_instances
    return {
        "id": f"{item.scan_id}-{index:02d}",
        "tier": candidate.tier,
        "family": candidate.family,
        "format": candidate.format,
        "question": question,
        "options": options_list,
        "answer_index": answer_index,
        "answer": answer,
        "distance": candidate.distance,
        "organ": candidate.organ,
        "support": {"instances": sorted(support_list)},
    }


def _render_scan(
    scan_id: str, items_list: list[_Item], settings: VqaSettings, id_to_position: dict[int, int]
) -> list[dict[str, Any]]:
    """A scan's questions, in order. The simple tier is worded first: its plain wording is also a main template,
    which a main question of the same scan then never takes, so a file never asks the same question twice."""
    deck = _TemplateDeck(settings.raw["seed"], scan_id)
    index_to_qa = {
        index: _render(item, settings, deck, id_to_position.get(id(item)), index)
        for index, item in enumerate(items_list)
        if item.candidate.tier == "simple"
    }
    taken = frozenset(qa["question"].split("\n")[0] for qa in index_to_qa.values())
    for index, item in enumerate(items_list):
        if index not in index_to_qa:
            index_to_qa[index] = _render(item, settings, deck, id_to_position.get(id(item)), index, taken)
    return [index_to_qa[index] for index in range(len(items_list))]


def _choose_simple(bundles_list: list[SimpleBundle]) -> list[tuple[SimpleBundle, list[Candidate]]]:
    """Per scan, the counterpart of its absence and of its choice: the place, or organ, that most still needs a
    "no", or a distractor, among the scans of its split and slice band -- counted from all their lesions first. A
    place's name tells nothing of the answer, nor does the acquisition."""
    ordered_list = sorted(bundles_list, key=lambda b: b.scan_id)
    place_to_need = Counter((b.split, b.band, b.positive.facts["target"]) for b in ordered_list)
    organ_to_need = Counter((b.split, b.band, b.positive.organ) for b in ordered_list if b.organ_to_choice)
    chosen_list = []
    for bundle in ordered_list:
        picked_list = [bundle.positive]
        place = max(sorted(bundle.place_to_negative), key=lambda p: place_to_need[(bundle.split, bundle.band, p)])
        place_to_need[(bundle.split, bundle.band, place)] -= 1
        picked_list.append(bundle.place_to_negative[place])
        if bundle.organ_to_choice:
            organ = max(sorted(bundle.organ_to_choice), key=lambda o: organ_to_need[(bundle.split, bundle.band, o)])
            organ_to_need[(bundle.split, bundle.band, organ)] -= 1
            picked_list.append(bundle.organ_to_choice[organ])
        if bundle.side_choice is not None:
            picked_list.append(bundle.side_choice)
        chosen_list.append((bundle, picked_list))
    return chosen_list


def _organ_members(anatomy: Anatomy, settings: VqaSettings) -> dict[str, list[str]]:
    """Per organ, the structures it is made of: its regions, and those proving it is in view."""
    return {
        organ: list(dict.fromkeys([*anatomy.organ_to_regions.get(organ, []), *vocab.get("visible_if_any", [])]))
        for organ, vocab in settings.organs.items()
    }


def _organ_boxes(scene: Scene, organ_to_members: dict[str, list[str]]) -> dict[str, Box]:
    """Per organ in view, the union of its structures' boxes."""
    organ_to_box = {}
    for organ, members_list in organ_to_members.items():
        boxes_list = [scene.structure_to_box[member] for member in members_list if member in scene.structure_to_box]
        if boxes_list:
            organ_to_box[organ] = union_box(boxes_list)
    return organ_to_box


def _mark_misplaced(scene: Scene, organ_to_members: dict[str, list[str]], margin_mm: float) -> None:
    """Make undecided each lesion whose label names one organ and whose position says otherwise: one lying beyond
    its organ's box by more than ``margin_mm``, or one the build dropped far from its organ (``far``). It stays
    undecided for that organ and for every organ its box reaches."""
    organ_to_box = _organ_boxes(scene, organ_to_members)
    if not organ_to_box or not scene.spacing:
        return
    margin_list = [math.ceil(margin_mm / step) for step in scene.spacing]
    lesions_list = []
    for lesion in scene.lesions_list:
        box = organ_to_box.get(lesion.organ)
        beyond = box is not None and lesion.bbox_voxel is not None and apart(lesion.bbox_voxel, box, margin_list)
        if lesion.bbox_voxel is None or not (beyond or lesion.far):
            lesions_list.append(lesion)
            continue
        reached = {organ for organ, other in organ_to_box.items() if not apart(lesion.bbox_voxel, other, margin_list)}
        lesions_list.append(replace(lesion, undecided_organs=lesion.undecided_organs | {lesion.organ, *reached}))
    scene.lesions_list = lesions_list


def _cut_organs(scene: Scene, organ_to_members: dict[str, list[str]]) -> frozenset[str]:
    """The organs the scan cuts: one of their structures reaches the volume's border, so a lesion may lie beyond."""
    return frozenset(
        organ
        for organ, box in _organ_boxes(scene, organ_to_members).items()
        if scene.shape and touches_edge(box, scene.shape)
    )


def _geometry(scene: Scene) -> dict[str, Any]:
    """The volume's spacing and each lesion's box on its grid: what the size of the lesion a question hinges on is
    measured from."""
    return {
        "spacing": [round(zoom, 4) for zoom in scene.spacing],
        "instances": {
            str(lesion.instance_id): [list(axis) for axis in lesion.bbox_voxel]
            for lesion in scene.lesions_list
            if lesion.bbox_voxel is not None
        },
    }


def _mcq_positions(items_list: list[_Item], seed: int) -> dict[int, int]:
    """The correct option's position, uniform per split, tier, family and option count.

    Each question takes the position its `_rank` draws while that letter has room: the group's size over its
    letters, the remainder going to letters in an order drawn per group. The questions left over fill the
    letters left short. A question more or less moves at most those left over, where taking the positions in
    turn would move every question behind it.
    """
    group_to_items: dict[tuple[str, str, str, int], list[_Item]] = defaultdict(list)
    for item in items_list:
        options_list = item.candidate.options
        if item.candidate.format == "mcq" and options_list:
            group_to_items[(item.split, item.candidate.tier, item.candidate.family, len(options_list))].append(item)
    id_to_position: dict[int, int] = {}
    for group, members_list in group_to_items.items():
        n_options = group[-1]
        order_list = sorted(
            range(n_options), key=lambda p: hashlib.sha256(f"{seed}:letters:{group}:{p}".encode()).digest()
        )
        extra = len(members_list) % n_options
        position_to_room = {p: len(members_list) // n_options + int(rank < extra) for rank, p in enumerate(order_list)}
        id_to_rank = {id(item): _rank(item, seed, "letter") for item in members_list}
        left_list: list[_Item] = []
        for item in sorted(members_list, key=lambda item: id_to_rank[id(item)]):
            wanted = id_to_rank[id(item)] % n_options
            if position_to_room[wanted]:
                id_to_position[id(item)] = wanted
                position_to_room[wanted] -= 1
            else:
                left_list.append(item)
        free_list = [p for p in range(n_options) for _ in range(position_to_room[p])]
        id_to_position.update((id(item), p) for item, p in zip(left_list, free_list, strict=True))
    return id_to_position


# -- entry point --------------------------------------------------------------------------------------


@dataclass
class ScanQuestions:
    """A scan's questions, in order, and its lesions' boxes (`_geometry`)."""

    split: str
    qa_list: list[dict[str, Any]]
    geometry: dict[str, Any]


def generate_questions(
    scenes: dict[str, Scene],
    anatomy: Anatomy,
    settings: VqaSettings,
    scope_list: list[str],
) -> dict[str, ScanQuestions]:
    """Every scene's questions; `attach_visibility` must have run first.

    ``scope_list`` holds the organs whose lesions are all annotated: only there may a question assert an absence, a
    count or that a lesion is the only one. An organ the scan cuts is not seen whole: it keeps only "a lesion is
    there".
    """
    organ_to_members = _organ_members(anatomy, settings)
    seed = settings.raw["seed"]
    items_list: list[_Item] = []
    bundles_list: list[SimpleBundle] = []
    for scan_id, scene in scenes.items():
        _mark_misplaced(scene, organ_to_members, settings.raw["misplaced_margin_mm"])
        scope = frozenset(scope_list) - _cut_organs(scene, organ_to_members)
        ctx = Context(anatomy, settings, scope, random.Random(f"{seed}:{scan_id}"))
        candidates_list = [candidate for family in FAMILIES.values() for candidate in family(scene, ctx)]
        selected_list = _select_for_scan(candidates_list, settings, ctx.rng)
        items_list += [_Item(scan_id, scene.split, candidate) for candidate in selected_list]
        bundle = simple_bundle(scene, ctx)
        if bundle is not None:
            bundles_list.append(bundle)
    items_list = _balance(items_list, settings)
    for bundle, picked_list in _choose_simple(bundles_list):
        items_list += [_Item(bundle.scan_id, bundle.split, candidate) for candidate in picked_list]

    id_to_position = _mcq_positions(items_list, seed)
    scan_to_items: dict[str, list[_Item]] = defaultdict(list)
    for item in items_list:
        scan_to_items[item.scan_id].append(item)
    return {
        scan_id: ScanQuestions(
            scene.split,
            _render_scan(scan_id, scan_to_items.get(scan_id, []), settings, id_to_position),
            _geometry(scene),
        )
        for scan_id, scene in scenes.items()
    }
