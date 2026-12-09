"""What one scan holds, as its questions see it: the lesions, and the structures in view.

Pure computation but for `read_anatomy_view` and `read_source_boxes`, which read masks. Everything a question
asserts is a predicate over a `Scene`, in three-valued logic: ``True``, ``False`` or ``None`` (undecided). A
question is kept only when its answer holds whatever the undecided values turn out to be.

A lesion's organ comes from its record alone -- the organ the source names when TotalSegmentator cannot refine
it, else the organ of its assigned regions, else that of its candidate regions (the keys of ``overlaps``).
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage

from lesioncompass.config import Config
from lesioncompass.profiles import AnatomyProfile, _side_of

PLACED_OUTCOMES = frozenset({"single", "merged", "relaxed", "shell-single", "shell-merged", "spread"})
# Per axis of the volume's grid, the first and last voxel index, both included -- as `bbox_voxel` in the records.
Box = list[list[int]]
GENERIC = "generic"
ANY_ORGAN = "*"  # in `undecided_organs`: nothing places the lesion, so it may belong to any organ


@dataclass(frozen=True)
class Lesion:
    """One instance of a scan, with what the questions may read off it.

    ``regions`` are the cascade's, empty for a lesion named by its localization or one no region claimed
    (``dropped``). A dropped lesion near its organ may lie in it, undecided there unless its annotation names the
    organ; ``near_sides`` are the sides it lies near, ``None`` for an organ without sides. One farther (``far``)
    the build takes for an annotation defect, but its mask is there: its label and its position disagree.
    ``undecided_organs`` are those a lesion may or may not belong to: its label and its position disagree (a
    ``far`` lesion, or one lying beyond its organ), or its regions span several organs (a ``generic`` lesion), or
    nothing places it (``ANY_ORGAN``).
    """

    instance_id: int
    organ: str
    regions: tuple[str, ...]
    outcome: str
    n_voxels: int
    longest_axis_mm: float | None
    overlaps: dict[str, float] = field(default_factory=dict, compare=False)
    geometry: dict[str, Any] | None = field(default=None, compare=False)
    dropped: bool = False
    annotated: bool = False
    near_sides: frozenset[str] | None = None
    bbox_voxel: tuple[tuple[int, int], ...] | None = field(default=None, compare=False)
    undecided_organs: frozenset[str] = frozenset()
    far: bool = False

    def undecided_for(self, organ: str | None) -> bool:
        return organ in self.undecided_organs or ANY_ORGAN in self.undecided_organs


@dataclass
class Scene:
    """One scan: its lesions, the structures shown to be in its field of view, and where they lie."""

    scan_id: str
    split: str
    lesions_list: list[Lesion]
    visible: frozenset[str] = frozenset()
    structure_to_box: dict[str, Box] = field(default_factory=dict)
    shape: tuple[int, ...] = ()
    spacing: tuple[float, ...] = ()


@dataclass(frozen=True)
class AnatomyView:
    """What a scan's anatomy mask shows: its grid, and the box of each structure in view."""

    shape: tuple[int, ...]
    spacing: tuple[float, ...]
    structure_to_box: dict[str, Box]


@dataclass
class Anatomy:
    """The method's anatomy as the questions need it: organs, their regions, phrases, blocks and profiles."""

    config: Config
    region_to_organ: dict[str, str]
    organ_to_regions: dict[str, list[str]]

    @classmethod
    def from_config(cls, config: Config) -> "Anatomy":
        """Organs are profile names, and their regions those the config gives them (`region_to_organ`)."""
        organ_to_regions: dict[str, list[str]] = {}
        for region, organ in config.region_to_organ.items():
            organ_to_regions.setdefault(organ, []).append(region)
        return cls(config, dict(config.region_to_organ), organ_to_regions)

    def region_phrase(self, region: str) -> str:
        return self.config.region_phrase(region)

    def profile(self, organ: str) -> AnatomyProfile:
        return self.config.name_to_profile.get(organ) or AnatomyProfile()

    def side_regions(self, organ: str, side: str) -> list[str]:
        return [region for region in self.organ_to_regions.get(organ, []) if _side_of(region) == side]

    def blocks(self, organ: str) -> list[frozenset[str]]:
        """The region sets inside which two regions are near: the organ's declared parts, else its sides."""
        groupings_list = [
            frozenset(g.regions_list)
            for g in self.profile(organ).groupings_list
            if g.scope == "part" and len(g.regions_list) > 1
        ]
        if groupings_list:
            return groupings_list
        sides = {_side_of(region) for region in self.organ_to_regions.get(organ, [])} - {None}
        return [frozenset(self.side_regions(organ, side)) for side in sorted(sides)]

    def distance(self, region: str, others: Iterable[str]) -> str:
        """How far a region lies from the nearest of ``others``: ``near`` (same block), ``medium`` (same
        organ) or ``far``."""
        organ = self.region_to_organ.get(region)
        same_organ_list = [other for other in others if other != region and self.region_to_organ.get(other) == organ]
        if not same_organ_list:
            return "far"
        blocks_list = [block for block in self.blocks(organ) if region in block]
        return "near" if any(other in block for block in blocks_list for other in same_organ_list) else "medium"

    def organ_of(self, record: dict[str, Any]) -> str:
        """The organ of a lesion record; ``generic`` when its regions span several organs or none."""
        localization = record.get("annotated_localization")
        if localization and not self.config.regions_for_localization(localization):
            return localization
        for regions in (record.get("assigned_regions") or [], list(record.get("overlaps") or {})):
            organs = {self.region_to_organ.get(region) for region in regions} - {None}
            if len(organs) == 1:
                return organs.pop()
        return GENERIC


def _lesion(record: dict[str, Any], anatomy: Anatomy) -> Lesion:
    """A record as a `Lesion`. A dropped lesion far from its organ is undecided there, and one of no organ
    everywhere; `generate._mark_misplaced` adds the organs its box reaches."""
    outcome = record.get("outcome") or ""
    organ = anatomy.organ_of(record)
    dropped = outcome not in PLACED_OUTCOMES and outcome != "annotated"
    near_sides: frozenset[str] | None = None
    far = False
    if outcome == "dropped":
        distance = record.get("organ_distance_mm")
        limit = anatomy.config.dropped_max_distance_mm
        far = distance is None or distance > limit
        side_to_distance = record.get("side_to_distance_mm")
        if side_to_distance is not None and not far:
            near_sides = frozenset(side for side, mm in side_to_distance.items() if mm <= limit)
    regions = tuple(record.get("assigned_regions") or ()) if not dropped else ()
    undecided_organs: frozenset[str] = frozenset({organ}) if far else frozenset()
    if organ == GENERIC:
        touched_list = [*(record.get("assigned_regions") or []), *(record.get("overlaps") or {})]
        organs = {anatomy.region_to_organ.get(region) for region in touched_list} - {None}
        undecided_organs = frozenset(organs) if organs and not dropped else frozenset({ANY_ORGAN})
    return Lesion(
        instance_id=int(record["instance_id"]),
        organ=organ,
        regions=regions,
        outcome=outcome,
        n_voxels=int(record.get("n_voxels") or 0),
        longest_axis_mm=record.get("longest_axis_mm"),
        overlaps=dict(record.get("overlaps") or {}),
        geometry=record.get("geometry"),
        dropped=dropped,
        annotated=bool(record.get("annotated_localization")),
        near_sides=near_sides,
        bbox_voxel=tuple(tuple(axis) for axis in record["bbox_voxel"]) if record.get("bbox_voxel") else None,
        undecided_organs=undecided_organs,
        far=far,
    )


def build_scenes(scan_to_records: dict[str, tuple[str, list[dict[str, Any]]]], anatomy: Anatomy) -> dict[str, Scene]:
    """One scene per scan, from ``scan_id -> (split, every lesion record of the scan)``, scans in id order and
    lesions in id order, so the scenes are the same whatever order the scans come in."""
    scan_to_scene: dict[str, Scene] = {}
    for scan_id in sorted(scan_to_records):
        split, records_list = scan_to_records[scan_id]
        id_to_record = {int(record["instance_id"]): record for record in records_list}
        lesions_list = [_lesion(id_to_record[instance_id], anatomy) for instance_id in sorted(id_to_record)]
        scan_to_scene[scan_id] = Scene(scan_id, split, lesions_list)
    return scan_to_scene


def nonzero_box(array: np.ndarray) -> Box | None:
    """The box of an array's non-zero voxels, from one projection per axis; ``None`` when there are none."""
    box = []
    for axis in range(array.ndim):
        others = tuple(other for other in range(array.ndim) if other != axis)
        hits = np.flatnonzero(array.any(axis=others))
        if not hits.size:
            return None
        box.append([int(hits[0]), int(hits[-1])])
    return box


def read_anatomy_view(mask_path: Path, region_to_index: dict[str, int], min_mm3: float) -> AnatomyView | None:
    """The regions with at least ``min_mm3`` in the anatomy mask -- those are in view -- and their boxes; ``None``
    without a mask. Only the box of the labeled voxels is scanned: most of a scan is background."""
    if not mask_path.exists():
        return None
    nii = nib.load(mask_path)
    array = np.asanyarray(nii.dataobj)
    if not np.issubdtype(array.dtype, np.integer):
        array = array.astype(np.uint16)
    shape = tuple(int(n) for n in array.shape[:3])
    spacing = tuple(float(zoom) for zoom in nii.header.get_zooms()[:3])
    labeled_box = nonzero_box(array)
    if labeled_box is None:
        return AnatomyView(shape, spacing, {})
    crop = array[tuple(slice(first, last + 1) for first, last in labeled_box)]
    counts = np.zeros(max(region_to_index.values(), default=0) + 1, dtype=np.int64)
    for slab in np.array_split(crop, max(1, crop.shape[-1] // 32), axis=-1):  # bincount widens to int64
        counts += np.bincount(slab.ravel(), minlength=len(counts))[: len(counts)]
    voxel_mm3 = float(np.prod(spacing))
    slices_list = ndimage.find_objects(crop)
    structure_to_box: dict[str, Box] = {}
    for region, index in region_to_index.items():
        slices = slices_list[index - 1] if 0 < index <= len(slices_list) else None
        if slices is not None and counts[index] * voxel_mm3 >= min_mm3:
            structure_to_box[region] = [
                [int(axis.start) + first, int(axis.stop) - 1 + first] for axis, (first, _) in zip(slices, labeled_box)
            ]
    return AnatomyView(shape, spacing, structure_to_box)


def read_source_boxes(label_to_path: dict[str, Path], shape: tuple[int, ...]) -> dict[str, Box]:
    """The boxes of a scan's source label masks, which lie on the anatomy mask's grid."""
    label_to_box: dict[str, Box] = {}
    for label, path in label_to_path.items():
        mask = np.asanyarray(nib.load(path).dataobj)
        if tuple(mask.shape[:3]) != tuple(shape):
            raise ValueError(f"{path} is {mask.shape[:3]}, not the volume's {tuple(shape)}")
        box = nonzero_box(mask > 0)
        if box is not None:
            label_to_box[label] = box
    return label_to_box


def union_box(boxes_list: list[Box]) -> Box:
    return [
        [min(b[axis][0] for b in boxes_list), max(b[axis][1] for b in boxes_list)] for axis in range(len(boxes_list[0]))
    ]


def apart(box: Box, other: Box, margin: list[int]) -> bool:
    """Whether two boxes are more than ``margin`` voxels apart along some axis."""
    return any(
        last < o_first - m or first > o_last + m for (first, last), (o_first, o_last), m in zip(box, other, margin)
    )


def touches_edge(box: Box, shape: tuple[int, ...]) -> bool:
    """Whether a box reaches the volume's border: the scan may cut what it holds."""
    return any(first == 0 or last == size - 1 for (first, last), size in zip(box, shape))


# -- predicates ---------------------------------------------------------------------------------------


def in_region(lesion: Lesion, region: str, anatomy: Anatomy) -> bool | None:
    """Whether a lesion lies in a region. Undecided when it overlaps the region by ``min_region_overlap`` without
    being assigned to it; when the cascade placed it by what it abuts and the region is another one on its side
    (any other one of an organ without sides); for a spread lesion, in the regions of its grouping it touches, or
    in all of them when it is not located (below); and for a dropped lesion near its organ, in the regions on a
    side it lies near (all of them for an organ without sides)."""
    organ = anatomy.region_to_organ.get(region)
    if lesion.undecided_for(organ):
        return None
    if lesion.organ != organ:
        return False
    if lesion.dropped:
        side = _side_of(region)
        return None if lesion.near_sides is None or side is None or side in lesion.near_sides else False
    if not lesion.regions:
        return None
    if lesion.outcome == "spread" and region in lesion.regions:
        # Not located: less than `spread_min_cover` of it lies in the regions, the rest could be in any of them.
        located = sum(lesion.overlaps.values()) >= anatomy.profile(lesion.organ).spread_min_cover
        return None if lesion.overlaps.get(region, 0.0) > 0 or not located else False
    if region in lesion.regions:
        return True
    if lesion.overlaps.get(region, 0.0) >= anatomy.config.min_region_overlap:
        return None
    if lesion.outcome.startswith("shell") and _side_of(region) in {_side_of(r) for r in lesion.regions}:
        return None
    return False


def in_organ(lesion: Lesion, organ: str) -> bool | None:
    """Whether a lesion belongs to an organ; a dropped one counts only when its annotation names the organ."""
    if lesion.undecided_for(organ):
        return None
    if lesion.organ != organ:
        return False
    return True if not lesion.dropped or lesion.annotated else None


def on_side(lesion: Lesion, organ: str, side: str) -> bool | None:
    """Whether a lesion lies on one side of a paired organ; undecided when it straddles both."""
    if lesion.undecided_for(organ):
        return None
    if lesion.organ != organ:
        return False
    if lesion.dropped:
        return None if lesion.near_sides is None or side in lesion.near_sides else False
    sides = {_side_of(region) for region in lesion.regions}
    if not lesion.regions or None in sides:
        return None
    if sides == {side}:
        return True
    return None if side in sides else False


def lesion_side(lesion: Lesion) -> str | None:
    """The one side a placed lesion lies on, else ``None``."""
    sides = {_side_of(region) for region in lesion.regions}
    return sides.pop() if len(sides) == 1 else None


def tally(values: Iterable[bool | None]) -> tuple[int, int]:
    """``(true, undecided)`` counts of a predicate over a scene's lesions."""
    values_list = list(values)
    return sum(value is True for value in values_list), sum(value is None for value in values_list)
