"""The prompts of one scan: its lesions placed and measured, then named.

Two passes per lesion class. `derive_instances` turns the masks into `Instance` objects (regions or phrase, geometry,
profile) and names nothing; `name_instances` names them, no wording decision reading a mask. No prompt is decided
before every lesion of the class is known, which is what an aggregate needs: "lesions in both lower lobes" exists only
because pass 2 sees the left and the right lesion at once.
"""

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from lesioncompass.assignment import (
    instance_components,
    organ_distance_mm,
    records_without_regions,
    source_components,
    split_label_into_regions,
)
from lesioncompass.config import Config
from lesioncompass.geometry import measure_geometry
from lesioncompass.profiles import AnatomyProfile, Grouping, PromptVariant, _side_of
from lesioncompass.source import label_path, scan_labels

logger = logging.getLogger(__name__)


@dataclass
class Instance:
    """One lesion of one source class, and all that pass 2 knows of it.

    ``regions`` is the cascade's answer, ``None`` when nothing claimed it; ``phrase`` is set instead when the source
    names the lesion's organ and TotalSegmentator has nothing finer. A ``spread`` lesion is named by a grouping, whose
    regions ``regions`` then holds. A ``dropped`` lesion near its organ joins the organ-wide prompts when an overlay
    localizes its class in an organ with regions (`label_localizations`), and otherwise withholds them.
    """

    instance_id: int
    mask: np.ndarray
    record: dict[str, Any]
    profile: AnatomyProfile
    regions: tuple[str, ...] | None = None
    phrase: str | None = None
    spread: Grouping | None = None
    dropped: bool = False


@dataclass
class DerivedLabel:
    """What pass 1 yields for one source class of one scan."""

    instances_list: list[Instance]
    records_list: list[dict[str, Any]]  # every record, including those no instance kept
    next_instance_id: int


def derive_instances(  # noqa: C901
    class_name: str,
    binary_mask: np.ndarray,
    instance_labels: np.ndarray | None,
    object_idx_list: list[int],
    ts_array: np.ndarray,
    config: Config,
    region_to_index: dict[str, int],
    zooms: tuple[float, ...],
    affine: np.ndarray,
    first_instance_id: int,
) -> DerivedLabel:
    """Pass 1: one source class's mask as instances, each placed and measured; no wording yet.

    A class with no region to be placed among, as one an overlay localizes in an organ TotalSegmentator cannot refine,
    is named from its localization's phrase; any other goes through the cascade, and its record gets the geometry
    (`geometry.py`) and, for a lesion named by a grouping, the `spread` outcome.
    """
    localization = config.localization_for_label(class_name)
    split = (
        source_components(instance_labels)
        if instance_labels is not None
        else instance_components(binary_mask, config, zooms)
    )
    if localization is not None:
        object_idx_list = [int(index) for index in np.unique(split.labels) if index]
        binary_mask = split.labels != 0
    class_regions_list = (
        config.regions_for_localization(localization)
        if config.localization_spec(localization) is not None
        else config.regions_for_label(class_name)
    )
    group_profile = (
        config.profile_for_localization(localization) if localization else config.profile_for_label(class_name)
    )

    if not class_regions_list:
        records_list = records_without_regions(split, object_idx_list, first_instance_id, zooms, affine, localization)
        phrase = config.localization_phrase(localization)
        instances_list = [
            Instance(record["instance_id"], split.labels == record["object_idx"], record, group_profile, phrase=phrase)
            for record in records_list
            if phrase is not None
        ]
        return DerivedLabel(instances_list, records_list, first_instance_id + len(records_list))

    regions_to_members, records_list, dropped_list = split_label_into_regions(
        binary_mask,
        ts_array,
        config,
        {region: region_to_index[region] for region in class_regions_list if region in region_to_index},
        first_instance_id,
        zooms,
        affine,
        class_regions_list,
        config.relaxed_threshold_for(class_name, localization),
        split,
    )
    if localization is not None:
        for record in records_list:
            record["annotated_localization"] = localization
    id_to_record = {record["instance_id"]: record for record in records_list}
    # A bare class is placed among every organ's regions: each lesion then takes its organ's profile.
    by_organ = (
        group_profile.name == "generic"
        and len({config.region_to_organ.get(region) for region in class_regions_list} - {None}) > 1
    )
    organ_to_regions: dict[str | None, list[str]] = {}
    for region in class_regions_list:
        if region in region_to_index:
            organ = config.region_to_organ.get(region) if by_organ else group_profile.name
            organ_to_regions.setdefault(organ, []).append(region)

    def organ_profile(organ: str | None) -> AnatomyProfile:
        return (config.name_to_profile.get(organ) if by_organ else None) or group_profile

    def own_overlaps(record: dict[str, Any], profile: AnatomyProfile) -> dict[str, float]:
        own = set(organ_to_regions.get(profile.name if by_organ else group_profile.name, []))
        return {region: share for region, share in record["overlaps"].items() if region in own}

    instances_list: list[Instance] = []
    for regions, members_list in regions_to_members.items():
        profile = organ_profile(config.region_to_organ.get(regions[0])) if regions else group_profile
        for grouped_id, mask in members_list:
            record = id_to_record[grouped_id]
            spread = profile.spread_grouping(own_overlaps(record, profile))
            if spread is not None:
                record["outcome"] = "spread"
                record["assigned_regions"] = list(spread.regions_list)
            instances_list.append(
                Instance(
                    instance_id=grouped_id,
                    mask=mask,
                    record=record,
                    profile=profile,
                    regions=tuple(spread.regions_list) if spread is not None else regions,
                    spread=spread,
                )
            )
    for dropped_id, mask in dropped_list:
        record = id_to_record[dropped_id]
        # A dropped lesion counts for the organ it lies nearest, among those a bare class could mean.
        organ_to_distance = {
            organ: organ_distance_mm(
                mask, record["bbox_voxel"], ts_array, [region_to_index[r] for r in regions_list], zooms
            )
            for organ, regions_list in organ_to_regions.items()
        }
        reached_list = [organ for organ, distance in organ_to_distance.items() if distance is not None]
        organ = min(reached_list, key=organ_to_distance.get) if reached_list else next(iter(organ_to_regions), None)
        profile = organ_profile(organ)
        spread = profile.spread_grouping(own_overlaps(record, profile))
        if spread is not None:
            record["outcome"] = "spread"
            record["assigned_regions"] = list(spread.regions_list)
            instances_list.append(
                Instance(dropped_id, mask, record, profile, regions=tuple(spread.regions_list), spread=spread)
            )
            continue
        record["organ_distance_mm"] = organ_to_distance.get(organ)
        side_to_indices: dict[str, list[int]] = {}
        for region in organ_to_regions.get(organ, []):
            if side := _side_of(region):
                side_to_indices.setdefault(side, []).append(region_to_index[region])
        if side_to_indices:
            side_to_distance = {
                side: organ_distance_mm(mask, record["bbox_voxel"], ts_array, side_indices, zooms)
                for side, side_indices in side_to_indices.items()
            }
            record["side_to_distance_mm"] = {
                side: distance for side, distance in side_to_distance.items() if distance is not None
            }
        instances_list.append(Instance(dropped_id, mask, record, profile, dropped=True))
    for organ, regions_list in organ_to_regions.items():
        profile = organ_profile(organ)
        if not profile.emits_relative:
            continue
        own_list = [i for i in instances_list if i.profile is profile]
        named_list = [i for i in own_list if i.regions is not None and i.spread is None]
        if not named_list:
            continue
        # The organ is its regions plus its own lesions: on a bare class, not every organ's.
        class_mask = binary_mask if not by_organ else np.logical_or.reduce([i.mask for i in own_list])
        id_to_geometry = measure_geometry(
            [(i.instance_id, i.mask, i.regions, i.record["bbox_voxel"]) for i in named_list],
            class_mask,
            ts_array,
            {region: region_to_index[region] for region in regions_list},
            zooms,
            affine,
        )
        for instance in named_list:
            instance.record["geometry"] = id_to_geometry.get(instance.instance_id)
    return DerivedLabel(instances_list, records_list, first_instance_id + len(records_list))


@dataclass(frozen=True)
class _Place:
    """Where a group of lesions is: its organ, its regions (the cascade's, or a grouping's or an aggregate's; ``None``
    for a place named by its phrase alone), the scope its prompts name, and the phrase naming it instead."""

    organ: str
    regions: tuple[str, ...] | None
    scope: str | None = None
    phrase: str | None = None


@dataclass
class _PromptWriter:
    """The prompts of one lesion class, in emission order: ``(text, mask, lesion ids, info)``."""

    config: Config
    emitted_list: list[tuple[str, np.ndarray, list[int], dict[str, Any]]] = field(default_factory=list)
    _ids_to_mask: dict[tuple[int, ...], np.ndarray] = field(default_factory=dict)

    def emit(
        self, text: str, members_list: list[Instance], place: _Place, wording: str, discriminating: bool | None = None
    ) -> None:
        """One prompt over ``members_list``, with its organ, wording and scope; a lesion set's mask is computed once."""
        ids = tuple(instance.instance_id for instance in members_list)
        if ids not in self._ids_to_mask:
            self._ids_to_mask[ids] = np.logical_or.reduce([instance.mask for instance in members_list])
        info: dict[str, Any] = {"organ": place.organ, "wording": wording}
        if place.scope is not None:
            # a relative word names a finer place than its region or phrase: never the whole organ
            info["scope"] = "part" if wording == "relative" else place.scope
        if discriminating is not None:
            info["discriminating"] = discriminating
        self.emitted_list.append((text, self._ids_to_mask[ids], list(ids), info))


@dataclass
class _Groups:
    """A class's instances, sorted by what names them."""

    regions_to_instances: dict[tuple[str, ...], list[Instance]] = field(default_factory=dict)
    phrase_to_instances: dict[str, list[Instance]] = field(default_factory=dict)
    spread_list: list[Instance] = field(default_factory=list)
    dropped_list: list[Instance] = field(default_factory=list)

    @property
    def grouped_list(self) -> list[tuple[tuple[str, ...], list[Instance]]]:
        """The cascade's groups, plus each spread lesion alone under its grouping's regions."""
        return list(self.regions_to_instances.items()) + [
            (instance.regions, [instance]) for instance in self.spread_list
        ]

    def within(self, regions: Iterable[str]) -> list[Instance]:
        """The grouped lesions whose regions all lie among ``regions``."""
        region_set = set(regions)
        return [
            instance for key, members_list in self.grouped_list if set(key) <= region_set for instance in members_list
        ]


def _sizes(instances_list: list[Instance]) -> list[float | None]:
    """The lesions' sizes: the longest side of their bounding box, in mm."""
    return [instance.record.get("longest_axis_mm") for instance in instances_list]


def name_instances(derived: DerivedLabel, config: Config) -> _PromptWriter:
    """Pass 2: name the instances of one class from what pass 1 measured; masks are only joined into the prompts'."""
    groups = _group_instances(derived.instances_list)
    writer = _PromptWriter(config)
    _cascade_group_prompts(writer, groups)
    _annotated_group_prompts(writer, groups)
    _spread_lesion_prompts(writer, groups)
    _aggregate_prompts(writer, groups)
    return writer


def _group_instances(instances_list: list[Instance]) -> _Groups:
    groups = _Groups()
    for instance in instances_list:
        if instance.dropped:
            groups.dropped_list.append(instance)
        elif instance.phrase is not None:
            groups.phrase_to_instances.setdefault(instance.phrase, []).append(instance)
        elif instance.spread is not None:
            groups.spread_list.append(instance)
        else:
            groups.regions_to_instances.setdefault(instance.regions, []).append(instance)
    return groups


def _group_prompts(
    writer: _PromptWriter, profile: AnatomyProfile, place: _Place, instances_list: list[Instance]
) -> None:
    """A group's own prompts, one per wording, then its finer ones."""
    for variant in profile.prompt_variants(place.regions or (), _sizes(instances_list), place.phrase):
        writer.emit(variant.text, instances_list, place, variant.wording)
    _finer_prompts(writer, profile, place, instances_list)


def _finer_prompts(
    writer: _PromptWriter, profile: AnatomyProfile, place: _Place, instances_list: list[Instance]
) -> None:
    """The prompts finer than a group's own, in two steps.

    1. In a group of two lesions or more, each lesion its size or its position tells apart from all
       the others, on its own mask: "nodule in the right upper lobe measuring 23 mm", "subpleural
       nodule in the right upper lobe".
    2. The group's finer places, on the mask of the lesions having the word, one or several:
       "subpleural nodules in the right upper lobe"; `name_scan` keeps step 1's when both write a text.

    A relative prompt says whether it singles one lesion out of several (`discriminating`).
    """
    regions = place.regions or ()
    sizes_list = _sizes(instances_list)
    geometries_list = [instance.record.get("geometry") for instance in instances_list]
    variants_list: list[tuple[list[int], PromptVariant]] = []
    if len(instances_list) >= 2:
        variants_list += [
            ([index], variant) for index, variant in profile.separating_variants(regions, sizes_list, place.phrase)
        ]
        variants_list += [
            ([index], variant)
            for index, variant in profile.relative_variants(regions, geometries_list, sizes_list, place.phrase)
        ]
    variants_list += profile.located_variants(regions, geometries_list, sizes_list, place.phrase)
    for indices_list, variant in variants_list:
        members_list = [instances_list[index] for index in indices_list]
        discriminating = len(members_list) == 1 and len(instances_list) >= 2 if variant.wording == "relative" else None
        writer.emit(variant.text, members_list, place, variant.wording, discriminating)


def _cascade_group_prompts(writer: _PromptWriter, groups: _Groups) -> None:
    """Each cascade group's prompts.

    A region that is a whole side of an organ ("left kidney") is a side form: withheld, with its
    variants, when a dropped lesion of that organ lies within `dropped_max_distance_mm` of that side.
    """
    config = writer.config
    profile_to_sides = _near_sides(groups, config)
    for regions, instances_list in groups.regions_to_instances.items():
        profile = instances_list[0].profile
        sides = {f"{side} {profile.organ}" for side in profile_to_sides.get(profile.name, set())}
        if len(regions) == 1 and profile.organ and config.region_phrase(regions[0]) in sides:
            continue
        # A part, unless its regions are all its organ has, as both kidneys are.
        organ_regions = config.organ_regions(config.region_to_organ.get(regions[0]))
        scope = "organ" if organ_regions and set(regions) == set(organ_regions) else "part"
        _group_prompts(writer, profile, _Place(profile.name, regions, scope), instances_list)


def _annotated_group_prompts(writer: _PromptWriter, groups: _Groups) -> None:
    """Each localization named by its phrase: the organ the source names."""
    for phrase, instances_list in groups.phrase_to_instances.items():
        localization = instances_list[0].record.get("annotated_localization")
        organ = writer.config.canonical_localization(localization) or "generic"
        place = _Place(organ, None, writer.config.localization_scope(localization), phrase)
        _group_prompts(writer, instances_list[0].profile, place, instances_list)


def _spread_lesion_prompts(writer: _PromptWriter, groups: _Groups) -> None:
    """A spread lesion has no prompt at its regions, only a `measuring` one when its size sets it apart."""
    for instance in groups.spread_list:
        covered_list = groups.within(instance.regions)
        phrase = instance.spread.phrases_list[0]
        place = _Place(instance.profile.name, instance.regions, instance.spread.scope)
        index = covered_list.index(instance)
        for separated, variant in instance.profile.separating_variants(instance.regions, _sizes(covered_list), phrase):
            if separated == index:
                writer.emit(variant.text, [instance], place, variant.wording)


def _near_dropped(groups: _Groups, config: Config) -> list[Instance]:
    """The dropped lesions within `dropped_max_distance_mm` of their organ: those that join or withhold its prompts."""
    return [
        instance
        for instance in groups.dropped_list
        if instance.record.get("organ_distance_mm") is not None
        and instance.record["organ_distance_mm"] <= config.dropped_max_distance_mm
    ]


def _near_sides(groups: _Groups, config: Config) -> dict[str, set[str]]:
    """Per profile, the sides a near dropped lesion lies within `dropped_max_distance_mm` of; both when
    its record says nothing of sides."""
    profile_to_sides: dict[str, set[str]] = {}
    for instance in _near_dropped(groups, config):
        side_to_distance = instance.record.get("side_to_distance_mm")
        if side_to_distance is None:
            side_to_distance = dict.fromkeys(("left", "right"), 0.0)
        sides = {side for side, distance in side_to_distance.items() if distance <= config.dropped_max_distance_mm}
        profile_to_sides.setdefault(instance.profile.name, set()).update(sides)
    return profile_to_sides


def _aggregate_prompts(writer: _PromptWriter, groups: _Groups) -> None:
    """Coarser prompts over the cascade groups: sides, `groupings`, organ forms (`aggregate_prompts`).

    Per profile, not per class: a single `lesions` class spanning several organs would otherwise
    aggregate nothing, or sweep a liver group into "both lungs". A lesion belongs to an aggregate when
    all its regions are among the aggregate's.

    A lesion of the profile the cascade dropped has no side: the "both" and paired forms are withheld,
    and the side forms of the sides it lies near. When an overlay localizes its class in an organ with
    regions (`label_localizations`), it joins the organ-wide forms; otherwise those would miss it, and are
    withheld too. Only a dropped lesion near its organ counts (`_near_dropped`); a far one is taken for an
    annotation defect and ignored.
    """
    regions_to_profile: dict[tuple[str, ...], AnatomyProfile] = {}
    profile_to_groups: dict[str, tuple[AnatomyProfile, dict[tuple[str, ...], list[float | None]]]] = {}
    for regions, members_list in groups.grouped_list:
        profile = regions_to_profile.setdefault(regions, members_list[0].profile)
        regions_to_sizes = profile_to_groups.setdefault(profile.name, (profile, {}))[1]
        regions_to_sizes.setdefault(regions, []).extend(_sizes(members_list))
    near_list = _near_dropped(groups, writer.config)
    profile_to_sides = _near_sides(groups, writer.config)
    for instance in near_list:
        if instance.record.get("annotated_localization"):
            profile_to_groups.setdefault(instance.profile.name, (instance.profile, {}))
    for profile, profile_groups in profile_to_groups.values():
        dropped_list = [instance for instance in near_list if instance.profile.name == profile.name]
        placed_list = [instance for instance in dropped_list if instance.record.get("annotated_localization")]
        unplaced = len(placed_list) < len(dropped_list)
        for aggregate in profile.aggregate_prompts(profile_groups, _sizes(placed_list)):
            near_side = aggregate.side is None or aggregate.side in profile_to_sides.get(profile.name, set())
            if dropped_list and ((aggregate.sided and near_side) or (unplaced and aggregate.scope == "organ")):
                continue
            covered_list = groups.within(aggregate.regions_list)
            if aggregate.scope == "organ":
                covered_list += placed_list
            if not covered_list:
                continue
            place = _Place(covered_list[0].profile.name, tuple(aggregate.regions_list), aggregate.scope)
            writer.emit(aggregate.text, covered_list, place, aggregate.wording)


def read_mask(path: Path) -> nib.Nifti1Image:
    """A lesion mask as the method reads it: its array and its affine, through a NIfTI header, whose float32
    affine then gives the voxel spacing every size is measured in."""
    nii = nib.load(path)
    return nib.Nifti1Image.from_bytes(nib.Nifti1Image(np.asanyarray(nii.dataobj), nii.affine).to_bytes())


@dataclass
class ScanPrompts:
    """One scan's prompts and lesions.

    ``prompts_list`` holds the prompts in emission order, each ``{"text", "info", "lesion_ids", "mask"}``; a text two
    classes both produce keeps the first. ``records_list`` holds every lesion record of the scan, with its class
    (``source_label``) and, for a placed lesion no prompt names, ``withheld``. ``lesion_labels`` holds every lesion's
    voxels under its id; a voxel two lesions of two classes share takes the later one's.
    """

    prompts_list: list[dict[str, Any]]
    records_list: list[dict[str, Any]]
    affine: np.ndarray | None
    lesion_labels: np.ndarray | None


def name_scan(
    scan: dict[str, Any], source_dir: Path, ts_array: np.ndarray, config: Config, region_to_index: dict[str, int]
) -> ScanPrompts:
    """Both passes over each lesion class of a scan, in the order `Config.split_classes` gives.

    The instance ids run over the whole scan, across classes. Classes that are not lesion classes are skipped.
    """
    scan_id = scan["scan_id"]
    instance_id = 1
    writers_list: list[_PromptWriter] = []
    class_records_list: list[tuple[str, list[dict[str, Any]]]] = []
    affine, lesion_labels = None, None
    for class_name in config.split_classes(scan_labels(source_dir, scan_id)):
        nii = read_mask(label_path(source_dir, scan_id, class_name))
        mask_array = np.asanyarray(nii.dataobj)
        binary_mask = mask_array != 0
        keep = config.keep_source_instances
        object_idx_list = [int(index) for index in np.unique(mask_array[binary_mask])] if keep else []
        instance_labels = mask_array if object_idx_list else None
        if binary_mask.shape != ts_array.shape:
            logger.warning(f"{scan_id}/{class_name}: mask {binary_mask.shape} vs anatomy {ts_array.shape}; skipped")
            continue
        derived = derive_instances(
            class_name,
            binary_mask,
            instance_labels,
            object_idx_list,
            ts_array,
            config,
            region_to_index,
            nii.header.get_zooms()[:3],
            nii.affine,
            instance_id,
        )
        instance_id = derived.next_instance_id
        affine = nii.affine
        if lesion_labels is None:
            lesion_labels = np.zeros(binary_mask.shape, dtype=np.uint16)
        for instance in derived.instances_list:
            lesion_labels[instance.mask] = instance.instance_id
        writers_list.append(name_instances(derived, config))
        class_records_list.append((class_name, derived.records_list))

    text_to_prompt: dict[str, dict[str, Any]] = {}
    for writer in writers_list:
        for text, mask, ids_list, info in writer.emitted_list:
            if text not in text_to_prompt:
                text_to_prompt[text] = {"text": text, "info": info, "lesion_ids": ids_list, "mask": mask}
    # A placed lesion whose every prompt a near dropped lesion withheld is in no prompt: `withheld`.
    covered = {i for prompt in text_to_prompt.values() for i in prompt["lesion_ids"]}
    records_list = []
    for class_name, class_records in class_records_list:
        for record in class_records:
            withheld = record["outcome"] != "dropped" and record["instance_id"] not in covered
            records_list.append({"source_label": class_name, **record, **({"withheld": True} if withheld else {})})
    return ScanPrompts(list(text_to_prompt.values()), records_list, affine, lesion_labels)
