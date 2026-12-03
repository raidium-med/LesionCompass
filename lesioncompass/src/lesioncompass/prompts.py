"""The prompts of one scan: its lesions placed and measured, then named.

Two passes per lesion class, and the boundary between them is the point:

    derive_instances   a mask becomes `Instance` objects -- geometry, regions or phrase, profile. Reads the
                       lesion mask and the anatomy mask; names nothing.
    name_instances     those instances become prompts. Reads neither mask; sees only what pass 1 measured.

No prompt is decided before every lesion of the class is known, which is what an aggregate needs: "lesions in both
lower lobes" exists only because pass 2 sees the left and the right lesion at once.

`name_scan` runs both passes over each lesion class of a scan, in the order the scan lists them.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from lesioncompass.assignment import (
    _records_without_regions,
    instance_components,
    organ_distance_mm,
    split_label_into_regions,
)
from lesioncompass.config import Config
from lesioncompass.geometry import measure_geometry
from lesioncompass.profiles import AnatomyProfile, Grouping, PromptVariant, _side_of
from lesioncompass.source import label_path, scan_labels

logger = logging.getLogger(__name__)


@dataclass
class Instance:
    """One lesion of one source class, and all that is known of it before it is named.

    The intermediate between the two passes: pass 2 sees nothing else -- no lesion mask, no anatomy mask,
    no cascade.

    ``regions`` is the cascade's answer, ``None`` when nothing claimed it. ``phrase`` is set *instead*
    when the source names the lesion's organ and TotalSegmentator has nothing finer to say; the two are
    exclusive.
    ``spread`` is the grouping a lesion too widely spread for the cascade is named by; ``regions``
    then holds the grouping's, so the aggregates cover it by the usual rule. ``dropped``: no region
    claimed it and the cascade dropped it; it only reaches the organ-wide prompts (`_aggregate_labels`).
    """

    instance_id: int
    mask: np.ndarray
    record: dict[str, Any]
    profile: "AnatomyProfile"
    regions: tuple[str, ...] | None = None
    phrase: str | None = None
    spread: Grouping | None = None
    dropped: bool = False
    core_mask: np.ndarray | None = None  # the lesion without its joined speckle, when that differs: its size


@dataclass
class DerivedLabel:
    """What pass 1 yields for one source class of one sample."""

    instances_list: list[Instance]
    records_list: list[dict[str, Any]]  # every record, including those no instance kept
    unassigned_list: list[dict[str, Any]]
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

    Returns a `DerivedLabel`: one `Instance` per lesion, with the cascade's regions (or the
    localisation's phrase, when TotalSegmentator cannot refine it), and in its record what pass 2
    needs: the outcome (`spread` for a lesion named by a grouping) and the geometry (`geometry.py`).
    """
    label_regions_list = config.regions_for_label(class_name)
    class_localization = config.localization_for_label(class_name)
    split = None if instance_labels is not None else instance_components(binary_mask, config, zooms)
    if class_localization is not None:
        # Every lesion of the class shares the localisation; a binary mask is split first, or the
        # localisation's phrase path would name the whole mask as one lesion.
        if instance_labels is None:
            instance_labels = np.where(binary_mask, split.labels, 0)
        object_idx_list = [int(index) for index in np.unique(instance_labels) if index]
        localization_to_ids: dict[str | None, list[int]] = {class_localization: object_idx_list}
    else:
        localization_to_ids = {None: list(object_idx_list)}

    instances_list: list[Instance] = []
    records_list: list[dict[str, Any]] = []
    unassigned_list: list[dict[str, Any]] = []
    instance_id = first_instance_id

    for localization, ids_list in localization_to_ids.items():
        # An empty region list is a decision, not a gap: the source says which organ the lesion is in and
        # TotalSegmentator has nothing finer, so it must not fall back to the class's regions and be dropped
        # for failing to match any of them. Only an unrecognised localisation -- or none at all -- falls back.
        group_regions_list = (
            config.regions_for_localization(localization)
            if config.localization_spec(localization) is not None
            else label_regions_list
        )
        group_profile = (
            config.profile_for_localization(localization) if localization else config.profile_for_label(class_name)
        )
        group_labels = instance_labels
        group_binary = binary_mask
        if localization is not None and instance_labels is not None:
            keep = np.isin(instance_labels, ids_list)
            group_labels = np.where(keep, instance_labels, 0)
            group_binary = keep

        if not group_regions_list:
            # TotalSegmentator has nothing finer than the source: name it from the phrase,
            # which is better than scoring it against regions that cannot claim it and dropping
            # the instance.
            phrase = config.localization_phrase(localization)
            source_labels = group_labels
            if source_labels is None:  # no source index: one record, under its first declared id (maybe not 1)
                source_labels = group_binary.astype(np.int32)
                source_labels *= min(ids_list, default=1)
            records = _records_without_regions(source_labels, ids_list, instance_id, zooms, affine, localization, split)
            records_list.extend(records)
            instance_id += len(records)
            if phrase is None:
                unassigned_list.extend({"source_label": class_name, **record} for record in records)
                continue
            for record in records:
                instance = Instance(
                    instance_id=record["instance_id"],
                    mask=source_labels == record["object_idx"],
                    record=record,
                    profile=group_profile,
                    phrase=phrase,
                    core_mask=None if split is None else (split.core_labels == record["object_idx"]) & group_binary,
                )
                instances_list.append(instance)
            continue

        dropped_list: list[tuple[int, np.ndarray]] = []
        group_regions, group_records = split_label_into_regions(
            group_binary,
            ts_array,
            config,
            {region: region_to_index[region] for region in group_regions_list if region in region_to_index},
            instance_id,
            zooms,
            affine,
            group_regions_list,
            group_labels,
            config.relaxed_threshold_for(class_name, localization),
            dropped_list,
            split,
        )
        instance_id += len(group_records)
        if localization is not None:
            for record in group_records:
                record["annotated_localization"] = localization
        records_list.extend(group_records)
        id_to_record = {record["instance_id"]: record for record in group_records}
        first_of_group = len(instances_list)
        # A bare class is placed among every organ's regions: each lesion then takes its organ's profile.
        by_organ = (
            group_profile.name == "generic"
            and len({config.region_to_organ.get(region) for region in group_regions_list} - {None}) > 1
        )
        organ_to_regions: dict[str | None, list[str]] = {}
        for region in group_regions_list:
            if region in region_to_index:
                organ = config.region_to_organ.get(region) if by_organ else group_profile.name
                organ_to_regions.setdefault(organ, []).append(region)

        def organ_profile(organ: str | None) -> "AnatomyProfile":
            return (config.name_to_profile.get(organ) if by_organ else None) or group_profile

        def own_overlaps(record: dict[str, Any], profile: "AnatomyProfile") -> dict[str, float]:
            own = set(organ_to_regions.get(profile.name if by_organ else group_profile.name, []))
            return {region: share for region, share in record["overlaps"].items() if region in own}

        for regions, instances in group_regions.items():
            profile = organ_profile(config.region_to_organ.get(regions[0])) if regions else group_profile
            for grouped_id, mask in instances:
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
            reached = {organ: distance for organ, distance in organ_to_distance.items() if distance is not None}
            organ = min(reached, key=reached.get) if reached else next(iter(organ_to_regions), None)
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
        group_instances_list = instances_list[first_of_group:]
        for organ, regions_list in organ_to_regions.items():
            profile = organ_profile(organ)
            if not profile.emits_relative:
                continue
            own_list = [i for i in group_instances_list if i.profile is profile]
            named_list = [i for i in own_list if i.regions is not None and i.spread is None]
            if not named_list:
                continue
            # The organ is its regions plus its own lesions: on a bare class, not every organ's.
            class_mask = group_binary if not by_organ else np.logical_or.reduce([i.mask for i in own_list])
            geometry = measure_geometry(
                [(i.instance_id, i.mask, i.regions, i.record["bbox_voxel"]) for i in named_list],
                class_mask,
                ts_array,
                {region: region_to_index[region] for region in regions_list},
                zooms,
                affine,
            )
            for instance in named_list:
                instance.record["geometry"] = geometry.get(instance.instance_id)

    unassigned_list.extend(
        {"source_label": class_name, **record} for record in records_list if record["outcome"] == "dropped"
    )
    if split is not None and localization_to_ids:
        unassigned_list.extend(
            {"source_label": class_name, "outcome": "discarded", **piece} for piece in split.discarded_list
        )
    return DerivedLabel(instances_list, records_list, unassigned_list, instance_id)


@dataclass(frozen=True)
class _Place:
    """Where a group of lesions is, as its labels record it.

    ``regions`` are the cascade's (``None`` for a place named by its phrase alone); ``phrase`` names
    the group instead of its regions -- a localisation named from its phrase.
    """

    kind: str
    organ: str
    regions: tuple[str, ...] | None
    phrases_list: list[str] | None
    scope: str | None = None
    phrase: str | None = None


@dataclass
class _LabelWriter:
    """The prompts of one lesion class, in emission order: ``(text, mask, lesion ids, prompt)``."""

    class_name: str
    config: Config
    emitted: list[tuple[str, np.ndarray, list[int], dict[str, Any]]] = field(default_factory=list)
    _ids_to_mask: dict[tuple[int, ...], np.ndarray] = field(default_factory=dict)

    def info(self, place: _Place, wording: str | None, noun: str | None) -> dict[str, Any]:
        """What the prompt names and how: its organ, its provenance, its wording, its noun and its scope."""
        info: dict[str, Any] = {"organ": place.organ, "provenance": place.kind, "source_label": self.class_name}
        if wording is not None:
            info["wording"] = wording
        if noun is not None:
            info["noun"] = noun
        info["n_regions"] = len(place.regions or ())
        if place.scope is not None:
            # a relative word names a finer place than its region or phrase: never the whole organ
            info["scope"] = "part" if wording == "relative" else place.scope
        return info

    def emit(
        self,
        label: str,
        members: list[Instance],
        place: _Place,
        wording: str | None = None,
        noun: str | None = None,
        discriminating: bool | None = None,
    ) -> None:
        """One prompt over ``members``; their mask union is computed once per set of lesions."""
        ids = tuple(instance.instance_id for instance in members)
        if ids not in self._ids_to_mask:
            self._ids_to_mask[ids] = np.logical_or.reduce([instance.mask for instance in members])
        info = self.info(place, wording, noun)
        if discriminating is not None:
            info["discriminating"] = discriminating
        prompt = {
            "label": label,
            "kind": place.kind,
            "info": info,
            "source_label": self.class_name,
            "finding": self.config.finding_plural if len(members) > 1 else self.config.finding_singular,
            "regions": list(place.regions) if place.regions else None,
            "region_phrases": place.phrases_list,
            "n_instances": len(members),
            "instances": [instance.record for instance in members],
        }
        self.emitted.append((label, self._ids_to_mask[ids], list(ids), prompt))


@dataclass
class _Groups:
    """A class's instances, sorted by what names them."""

    by_regions: dict[tuple[str, ...], list[Instance]] = field(default_factory=dict)
    by_phrase: dict[str, list[Instance]] = field(default_factory=dict)
    spread_list: list[Instance] = field(default_factory=list)
    dropped_list: list[Instance] = field(default_factory=list)
    # The last localisation to contribute a group names its profile; disjoint groups make it moot.
    group_to_profile: dict[tuple[str, ...] | str, "AnatomyProfile"] = field(default_factory=dict)

    @property
    def grouped_list(self) -> list[tuple[tuple[str, ...], list[Instance]]]:
        """The cascade's groups, plus each spread lesion alone under its grouping's regions."""
        return list(self.by_regions.items()) + [(instance.regions, [instance]) for instance in self.spread_list]


def _sizes(instances: list[Instance]) -> list[float | None]:
    return [instance.record.get("longest_axis_mm") for instance in instances]


def name_instances(class_name: str, derived: DerivedLabel, config: Config) -> _LabelWriter:
    """Pass 2: name the instances of one class. Nothing here reads a mask: every input is in the instances."""
    groups = _group_instances(derived.instances_list)
    writer = _LabelWriter(class_name, config)
    _region_group_labels(writer, groups)
    _annotated_group_labels(writer, groups)
    _spread_lesion_labels(writer, groups)
    _aggregate_labels(writer, groups)
    return writer


def _group_instances(instances_list: list[Instance]) -> _Groups:
    groups = _Groups()
    for instance in instances_list:
        if instance.dropped:
            groups.dropped_list.append(instance)
        elif instance.phrase is not None:
            groups.by_phrase.setdefault(instance.phrase, []).append(instance)
            groups.group_to_profile[instance.phrase] = instance.profile
        elif instance.spread is not None:
            groups.spread_list.append(instance)
        else:
            groups.by_regions.setdefault(instance.regions, []).append(instance)
            groups.group_to_profile[instance.regions] = instance.profile
    return groups


def _profile_of(writer: _LabelWriter, groups: _Groups, key: tuple[str, ...] | str) -> "AnatomyProfile":
    return groups.group_to_profile.get(key) or writer.config.profile_for_label(writer.class_name)


def _group_labels(writer: _LabelWriter, profile: "AnatomyProfile", place: _Place, instances: list[Instance]) -> None:
    """A group's own labels, one per wording, then its finer ones."""
    for variant in profile.prompt_variants(place.regions or (), _sizes(instances), place.phrase):
        writer.emit(variant.label, instances, place, variant.wording, variant.noun)
    _finer_labels(writer, profile, place, instances)


def _finer_labels(writer: _LabelWriter, profile: "AnatomyProfile", place: _Place, instances: list[Instance]) -> None:
    """The labels finer than a group's own, in two steps.

    1. In a group of two lesions or more, each lesion its size or its position tells apart from all
       the others, on its own mask: "nodule in the right upper lobe measuring 23 mm", "subpleural
       nodule in the right upper lobe".
    2. The group's finer places, on the mask of the lesions having the word, one or several:
       "subpleural nodules in the right upper lobe" -- unless step 1 already wrote the same text.

    A relative label says whether it singles one lesion out of several (`discriminating`).
    """
    regions = place.regions or ()
    sizes_list = _sizes(instances)
    geometries_list = [instance.record.get("geometry") for instance in instances]
    singled_list: list[tuple[list[int], PromptVariant]] = []
    if len(instances) >= 2:
        singled_list += [
            ([index], variant) for index, variant in profile.separating_variants(regions, sizes_list, place.phrase)
        ]
        singled_list += [
            ([index], variant)
            for index, variant in profile.relative_variants(regions, geometries_list, sizes_list, place.phrase)
        ]
    singled_labels = {variant.label for _, variant in singled_list}
    located_list = [
        (members_list, variant)
        for members_list, variant in profile.located_variants(regions, geometries_list, sizes_list, place.phrase)
        if variant.label not in singled_labels
    ]
    for members_list, variant in singled_list + located_list:
        members = [instances[index] for index in members_list]
        discriminating = len(members) == 1 and len(instances) >= 2 if variant.wording == "relative" else None
        writer.emit(variant.label, members, place, variant.wording, variant.noun, discriminating)


def _region_group_labels(writer: _LabelWriter, groups: _Groups) -> None:
    """Each cascade group's labels.

    A region that is a whole side of an organ ("left kidney") is a side form: withheld, with its
    variants, when a dropped lesion of that organ lies within `dropped_max_distance_mm` of that side.
    """
    config = writer.config
    profile_to_sides = _near_sides(groups, config)
    for regions, instances in groups.by_regions.items():
        profile = _profile_of(writer, groups, regions)
        near_sides = profile_to_sides.get(profile.name, set())
        sides = {f"{side} {profile.organ}" for side in near_sides}
        if len(regions) == 1 and profile.organ and config.region_phrase(regions[0]) in sides:
            continue
        phrases_list = [config.region_phrase(region) for region in regions]
        # A cascade group names at most `max_merged_regions` regions: a part, `n_regions` saying how big --
        # unless they are all its organ has, as the pancreas alone or both kidneys are.
        organ_regions = config.organ_regions(config.region_to_organ.get(regions[0]))
        scope = "organ" if organ_regions and set(regions) == set(organ_regions) else "part"
        place = _Place("generated", instances[0].profile.name, regions, phrases_list, scope)
        _group_labels(writer, profile, place, instances)


def _annotated_group_labels(writer: _LabelWriter, groups: _Groups) -> None:
    """Each localisation named by its phrase: the organ the source names."""
    for phrase, instances in groups.by_phrase.items():
        profile = groups.group_to_profile.get(phrase) or instances[0].profile
        _phrase_labels(writer, profile, phrase, instances[0].record.get("annotated_localization"), instances)


def _phrase_labels(
    writer: _LabelWriter, profile: "AnatomyProfile", phrase: str, localization: str | None, instances: list[Instance]
) -> None:
    """A localisation named by its phrase."""
    organ = writer.config.canonical_localization(localization) or "generic"
    scope = writer.config.localization_scope(localization)
    _group_labels(writer, profile, _Place("annotated", organ, None, [phrase], scope, phrase), instances)


def _spread_lesion_labels(writer: _LabelWriter, groups: _Groups) -> None:
    """A spread lesion has no label at its regions, only a `measuring` one when its size sets it apart."""
    grouped_list = groups.grouped_list
    for instance in groups.spread_list:
        covered = [other for regions, group in grouped_list if set(regions) <= set(instance.regions) for other in group]
        phrase = instance.spread.phrases_list[0]
        place = _Place("generated", instance.profile.name, instance.regions, [phrase], instance.spread.scope)
        index = covered.index(instance)
        for separated, variant in instance.profile.separating_variants(instance.regions, _sizes(covered), phrase):
            if separated == index:
                writer.emit(variant.label, [instance], place, variant.wording, variant.noun)


def _is_near(record: dict[str, Any], config: Config) -> bool:
    """Whether a dropped lesion lies within `dropped_max_distance_mm` of its candidate regions."""
    distance = record.get("organ_distance_mm")
    return distance is not None and distance <= config.dropped_max_distance_mm


def _near_dropped(groups: _Groups, config: Config) -> list[Instance]:
    """The dropped lesions near their organ: those that join or withhold its prompts."""
    return [instance for instance in groups.dropped_list if _is_near(instance.record, config)]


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


def _aggregate_labels(writer: _LabelWriter, groups: _Groups) -> None:
    """Coarser prompts over the cascade groups: sides, `groupings`, organ forms (`aggregate_prompts`).

    Per profile, not per class: a single `lesions` class spanning several organs would otherwise
    aggregate nothing, or sweep a liver group into "both lungs". A lesion belongs to an aggregate when
    all its regions are among the aggregate's.

    A lesion of the profile the cascade dropped has no side: the "both" and paired forms are withheld,
    and the side forms of the sides it lies near. If its annotation names the organ it joins the
    organ-wide forms; otherwise those would miss it, and are withheld too. Only a dropped lesion near
    its organ counts (`_near_dropped`); a far one is taken for an annotation defect and ignored.
    """
    grouped_list = groups.grouped_list
    regions_to_sizes: dict[tuple[str, ...], list[float | None]] = {}
    for regions, instances in grouped_list:
        regions_to_sizes.setdefault(regions, []).extend(_sizes(instances))
    profile_to_groups: dict[str, tuple[AnatomyProfile, dict[tuple[str, ...], list[float | None]]]] = {}
    for regions, sizes_list in regions_to_sizes.items():
        spread_profile = next((i.profile for i in groups.spread_list if i.regions == regions), None)
        profile = groups.group_to_profile.get(regions) or spread_profile
        profile = profile or writer.config.profile_for_label(writer.class_name)
        profile_to_groups.setdefault(profile.name, (profile, {}))[1][regions] = sizes_list
    near_list = _near_dropped(groups, writer.config)
    profile_to_sides = _near_sides(groups, writer.config)
    for instance in near_list:
        if instance.record.get("annotated_localization"):
            profile_to_groups.setdefault(instance.profile.name, (instance.profile, {}))
    for profile, profile_groups in profile_to_groups.values():
        dropped = [instance for instance in near_list if instance.profile.name == profile.name]
        placed = [instance for instance in dropped if instance.record.get("annotated_localization")]
        unplaced = len(placed) < len(dropped)
        for aggregate in profile.aggregate_prompts(profile_groups, _sizes(placed)):
            near_side = aggregate.side is None or aggregate.side in profile_to_sides.get(profile.name, set())
            if dropped and ((aggregate.sided and near_side) or (unplaced and aggregate.scope == "organ")):
                continue
            covered_regions = set(aggregate.regions_list)
            covered = [
                instance
                for regions, instances in grouped_list
                if set(regions) <= covered_regions
                for instance in instances
            ]
            if aggregate.scope == "organ":
                covered += placed
            if not covered:
                continue
            phrases_list = [writer.config.region_phrase(region) for region in aggregate.regions_list]
            place = _Place(
                "aggregate", covered[0].profile.name, tuple(aggregate.regions_list), phrases_list, aggregate.scope
            )
            writer.emit(aggregate.label, covered, place, aggregate.wording, aggregate.noun)


def _carries_declared_values(mask_array: np.ndarray, binary_mask: np.ndarray, object_idx_list: list[int]) -> bool:
    """Whether a mask's values are its declared object indices, so that each is a kept instance -- a lesion declared
    alone too, in however many pieces. A binary mask stored as 0/255 under a declared [1] is not."""
    if not object_idx_list:
        return False
    return set(np.unique(mask_array[binary_mask]).tolist()) <= set(object_idx_list)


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
    (``source_label``) and, for a placed lesion no prompt names, ``withheld``. ``unassigned_list`` holds the lesions
    no prompt names -- dropped or withheld -- and the specks left out (``discarded``). ``lesion_labels`` holds every
    lesion's voxels under its id; a voxel two lesions of two classes share takes the later one's.
    """

    prompts_list: list[dict[str, Any]]
    records_list: list[dict[str, Any]]
    unassigned_list: list[dict[str, Any]]
    affine: np.ndarray | None
    lesion_labels: np.ndarray | None


def name_scan(
    scan: dict[str, Any], source_dir: Path, ts_array: np.ndarray, config: Config, region_to_index: dict[str, int]
) -> ScanPrompts:
    """Both passes over each lesion class of a scan, in the order the scan lists them.

    The instance ids run over the whole scan, across classes. Classes that are not lesion classes are skipped.
    """
    scan_id = scan["scan_id"]
    label_to_ids: dict[str, list[int]] = scan.get("labels_to_object_idx") or {}
    instance_id = 1
    writers_list: list[_LabelWriter] = []
    class_records_list: list[tuple[str, list[dict[str, Any]]]] = []
    unassigned: list[dict[str, Any]] = []
    affine, lesion_labels = None, None
    for class_name in scan_labels(source_dir, scan):
        if not config.should_split(class_name):
            continue
        nii = read_mask(label_path(source_dir, scan_id, class_name))
        mask_array = np.asanyarray(nii.dataobj)
        binary_mask = mask_array != 0
        object_idx_list = (label_to_ids.get(class_name) or []) if config.keep_source_instances else []
        instance_labels = mask_array if _carries_declared_values(mask_array, binary_mask, object_idx_list) else None
        if object_idx_list and instance_labels is None:
            logger.warning(f"{scan_id}/{class_name}: mask values are not its declared indices; split as a binary mask")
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
        unassigned.extend(derived.unassigned_list)
        writers_list.append(name_instances(class_name, derived, config))
        class_records_list.append((class_name, derived.records_list))

    text_to_prompt: dict[str, dict[str, Any]] = {}
    for writer in writers_list:
        for text, mask, ids_list, prompt in writer.emitted:
            if text not in text_to_prompt:
                text_to_prompt[text] = {"text": text, "info": prompt["info"], "lesion_ids": ids_list, "mask": mask}
    # A placed lesion all of whose prompts a nearby dropped one withheld (`_near_sides`) is in no prompt: recorded
    # with the dropped ones, its own outcome telling them apart, so that every lesion of the scan is somewhere.
    covered = {i for prompt in text_to_prompt.values() for i in prompt["lesion_ids"]}
    records_list = []
    for class_name, class_records in class_records_list:
        for record in class_records:
            withheld = record["outcome"] != "dropped" and record["instance_id"] not in covered
            if withheld:
                unassigned.append({"source_label": class_name, **record, "withheld": True})
            records_list.append({"source_label": class_name, **record, **({"withheld": True} if withheld else {})})
    return ScanPrompts(list(text_to_prompt.values()), records_list, unassigned, affine, lesion_labels)
