"""Which anatomical region names an instance, and the instances themselves.

Pure computation: no I/O and no TotalSegmentator, so the cascade can be replayed against other thresholds without
segmenting anything again.

The cascade, in order (Sec. 3.1 of the paper): one region holding at least `overlap_threshold` of the instance, named
with a second one holding `second_region_threshold`; else the best pair summing to it; else one region above the
relaxed floor; else the regions the instance *abuts*, read off a shell around it; else nothing, and the instance is
dropped. The shell tier exists because the first three divide by the instance volume, which collapses on a large
mass: TotalSegmentator segments parenchyma, a tumour is not parenchyma, so the bigger the mass the smaller the share
any region holds. Only regions holding `min_region_overlap` of the instance are candidates, and two regions named
together belong to one organ: a mass on a rib and a lobe is one place in neither.
"""

import itertools
from collections import Counter
from typing import Any, NamedTuple

import cc3d
import numpy as np
from scipy import ndimage

from lesioncompass.config import Config, FragmentBand


def assign_instance(
    region_to_overlap: dict[str, float], regions_list: list[str], config: Config, relaxed_threshold: float | None
) -> tuple[tuple[str, ...], str] | None:
    """The cascade's tiers on the instance's own voxels: ``(regions, outcome)``, or ``None`` when none claims it."""
    region_to_organ = config.region_to_organ or None
    second_threshold = config.second_region_threshold
    floor = max(config.min_region_overlap, np.finfo(float).tiny)
    candidates_list = [region for region in regions_list if region_to_overlap.get(region, 0.0) >= floor]
    if not candidates_list:
        return None

    best_region = max(candidates_list, key=lambda region: region_to_overlap[region])
    if region_to_overlap[best_region] >= config.overlap_threshold:
        organ = (region_to_organ or {}).get(best_region, best_region)
        shared_list = [
            region
            for region in candidates_list
            if region != best_region
            and second_threshold is not None
            and region_to_overlap[region] >= second_threshold
            and (region_to_organ is None or region_to_organ.get(region, region) == organ)
        ]
        if shared_list:
            second = max(shared_list, key=lambda region: region_to_overlap[region])
            return tuple(region for region in candidates_list if region in {best_region, second}), "merged"
        return (best_region,), "single"
    pairs = (
        pair
        for pair in itertools.combinations(candidates_list, 2)
        if region_to_organ is None or len({region_to_organ.get(region, region) for region in pair}) == 1
    )
    best_pair = max(pairs, key=lambda pair: sum(region_to_overlap[r] for r in pair), default=None)
    if best_pair is not None and sum(region_to_overlap[region] for region in best_pair) >= config.overlap_threshold:
        return best_pair, "merged"
    if relaxed_threshold is not None and region_to_overlap[best_region] >= relaxed_threshold:
        return (best_region,), "relaxed"
    return None


def _mask_bbox(mask: np.ndarray) -> tuple[slice, ...] | None:
    """The mask's bounding box, from one projection per axis; ``None`` if it is empty."""
    bounds_list = []
    for axis in range(mask.ndim):
        present = np.flatnonzero(mask.any(axis=tuple(other for other in range(mask.ndim) if other != axis)))
        if present.size == 0:
            return None
        bounds_list.append(slice(int(present[0]), int(present[-1]) + 1))
    return tuple(bounds_list)


def _attach_fragments(
    components: np.ndarray, zooms: tuple[float, ...], bands_list: list[FragmentBand]
) -> tuple[np.ndarray, dict[int, int]]:
    """Relabel speckle-sized components with the id of the nearest real instance within reach.

    Annotation speckle -- pieces of a few voxels sitting off a lesion -- would each become an
    instance of its own, which both inflates the instance count and pluralises the prompts
    ("lesions in ..." for one mass plus ten specks).

    A piece under the last band's volume is speckle. It joins the instance closest to any of its
    voxels (centre to centre) when that instance lies within its band's ``max_distance_mm``. Beyond,
    it stays an instance of its own -- a piece that size may be a small lesion drawn on purpose -- or,
    in a ``discard`` band, is left out: a piece too small to be a lesion, alone, is a stray mark.
    Without any instance in the mask, every piece is beyond reach.

    Returns ``(relabelled components, fragment id -> parent id)``.
    """
    if not bands_list:
        return components, {}
    volumes = np.bincount(components.reshape(-1)) * float(np.prod(zooms[:3]))
    below_mm3 = bands_list[-1].below_mm3
    fragment_ids = [i for i in range(1, len(volumes)) if volumes[i] < below_mm3]
    parent_ids = [i for i in range(1, len(volumes)) if volumes[i] >= below_mm3]
    if not fragment_ids:
        return components, {}

    bbox = _mask_bbox(components != 0)
    offset_list = tuple(box.start for box in bbox)
    cropped = components[bbox]
    if parent_ids:
        # `indices` maps each voxel of the components' box, which holds every parent, to its nearest parent voxel.
        distances, indices = ndimage.distance_transform_edt(
            ~np.isin(cropped, parent_ids), sampling=zooms[:3], return_indices=True
        )

    fragment_to_parent: dict[int, int] = {}
    relabelled = components.copy()
    for fragment_id in fragment_ids:
        voxels = np.argwhere(cropped == fragment_id)
        band = next(band for band in bands_list if volumes[fragment_id] < band.below_mm3)
        reach = None
        if parent_ids:
            reach_list = distances[tuple(voxels.T)]
            closest = int(reach_list.argmin())
            reach = float(reach_list[closest])
        if reach is not None and reach <= band.max_distance_mm:
            seed = tuple(voxels[closest])
            nearest = tuple(int(axis[seed]) + offset for axis, offset in zip(indices, offset_list))
            fragment_to_parent[fragment_id] = int(components[nearest])
            relabelled[components == fragment_id] = fragment_to_parent[fragment_id]
        elif band.discard:
            relabelled[components == fragment_id] = 0
    return relabelled, fragment_to_parent


def assign_by_shell(
    instance_mask: np.ndarray,
    bbox: tuple[slice, ...],
    ts_array: np.ndarray,
    zooms: tuple[float, ...],
    index_to_region: dict[int, str],
    regions_list: list[str],
    config: Config,
) -> tuple[tuple[str, ...], str] | None:
    """Assign an instance by the tissue it abuts, when none of it sits inside a region.

    Overlap divides by the *instance*, which suits an organ that contains its lesion. It fails on a
    large mass: the mass replaces the parenchyma it grew in, TotalSegmentator labels almost none of
    it, and the measure collapses -- a 45 mm lung mass on the oblique fissure came out at 2.6% total
    overlap, beyond the reach of any threshold. What the lesion *abuts* is the telling quantity.

    Fractions are normalised over the shell's *region* voxels: a shell also touches mediastinum,
    chest wall or bowel, none of which says where the lesion grew. A shell holding less than
    ``min_shell_region_fraction`` of candidate tissue leaves the instance unassigned rather than
    guessing.
    """
    if config.shell_mm <= 0:
        return None
    pad_list = [int(np.ceil(config.shell_mm / zoom)) + 1 for zoom in zooms]
    wide = tuple(
        slice(max(0, box.start - pad), min(dim, box.stop + pad))
        for box, pad, dim in zip(bbox, pad_list, ts_array.shape)
    )
    grown_source = np.zeros(ts_array.shape, dtype=bool)
    grown_source[bbox] = instance_mask
    instance = grown_source[wide]
    shell = ndimage.binary_dilation(instance, structure=_spacing_aware_ball(config.shell_mm, zooms)) & ~instance
    n_shell = int(shell.sum())
    if not n_shell:
        return None
    counts = np.bincount(ts_array[wide][shell].ravel())
    n_region = int(sum(counts[index] for index in index_to_region if index < len(counts)))
    if n_region / n_shell < config.min_shell_region_fraction:
        return None
    fractions = {region: counts[index] / n_region for index, region in index_to_region.items() if index < len(counts)}
    ordered = sorted(fractions.items(), key=lambda pair: -pair[1])
    if not ordered or ordered[0][1] == 0:
        return None
    organ = config.region_to_organ.get(ordered[0][0], ordered[0][0])
    partner = next(
        (
            pair
            for pair in ordered[1:]
            if config.region_to_organ.get(pair[0], pair[0]) == organ or not config.region_to_organ
        ),
        None,
    )
    if ordered[0][1] >= config.overlap_threshold:
        second = config.second_region_threshold
        if partner is None or second is None or partner[1] < second:
            return (ordered[0][0],), "shell-single"
    if partner is not None and ordered[0][1] + partner[1] >= config.overlap_threshold:
        chosen = {ordered[0][0], partner[0]}
        return tuple(region for region in regions_list if region in chosen), "shell-merged"
    return None


def _instance_overlaps(
    instance_crop: np.ndarray, ts_crop: np.ndarray, index_to_region: dict[int, str], n_voxels: int
) -> dict[str, float]:
    """Overlap with **every** candidate region, zeros included, so the record is self-contained."""
    if not index_to_region:
        return {}
    counts = np.bincount(ts_crop[instance_crop].ravel(), minlength=max(index_to_region) + 1)
    return {region: float(counts[index]) / n_voxels for index, region in index_to_region.items()}


def _instance_geometry(
    instance_crop: np.ndarray,
    bbox: tuple[slice, ...],
    zooms: tuple[float, ...],
    affine: np.ndarray,
    core_crop: np.ndarray,
) -> dict[str, Any]:
    """Size and position of an instance, in voxels and in millimetres.

    Recorded so that a later prompt variant can talk about how big a lesion is or where it sits
    without re-reading the volumes -- regenerating this would mean re-running the whole pipeline.

    The size (``volume_mm3``, ``bbox_size_mm``, ``longest_axis_mm``) is the lesion's own, ``core_crop``,
    without the speckle `_attach_fragments` joined to it: a speck 9 mm off a 4 mm lesion is part of
    its mask, not of its size. The box and the centroid cover the whole mask, which they crop.
    """
    origin = np.array([s.start for s in bbox]).reshape(3, 1)
    coords = np.array(np.where(instance_crop)) + origin
    core_coords = np.array(np.where(core_crop)) + origin
    centroid_voxel = coords.mean(axis=1)
    lower, upper = coords.min(axis=1), coords.max(axis=1)
    core_lower, core_upper = core_coords.min(axis=1), core_coords.max(axis=1)
    bbox_size_mm = [float((core_upper[i] - core_lower[i] + 1) * zooms[i]) for i in range(3)]
    centroid_mm = affine[:3, :3] @ centroid_voxel + affine[:3, 3]
    return {
        "volume_mm3": round(core_coords.shape[1] * float(np.prod(zooms)), 3),
        "longest_axis_mm": round(max(bbox_size_mm), 2),
        "centroid_voxel": [int(round(c)) for c in centroid_voxel],
        "centroid_mm": [round(float(c), 2) for c in centroid_mm],
        "bbox_voxel": [[int(lower[i]), int(upper[i])] for i in range(3)],
        "bbox_size_mm": [round(v, 2) for v in bbox_size_mm],
    }


ORGAN_DISTANCE_REACH_MM = 50.0  # `organ_distance_mm` is None beyond this


def organ_distance_mm(
    mask: np.ndarray,
    bbox_voxel: list[list[int]],
    ts_array: np.ndarray,
    indices_list: list[int],
    zooms: tuple[float, ...],
) -> float | None:
    """The shortest distance from an instance to any of the regions ``indices_list``, in mm.

    Measured in a crop ``ORGAN_DISTANCE_REACH_MM`` around the instance's inclusive box; None when no
    region lies within it.
    """
    box = tuple(
        slice(
            max(lower - int(np.ceil(ORGAN_DISTANCE_REACH_MM / zoom)), 0),
            upper + int(np.ceil(ORGAN_DISTANCE_REACH_MM / zoom)) + 1,
        )
        for (lower, upper), zoom in zip(bbox_voxel, zooms)
    )
    regions = np.isin(ts_array[box], indices_list)
    if not regions.any():
        return None
    distance = float(ndimage.distance_transform_edt(~regions, sampling=zooms)[mask[box]].min())
    return round(distance, 2) if distance <= ORGAN_DISTANCE_REACH_MM else None


def _spacing_aware_ball(radius_mm: float, zooms: tuple[float, ...]) -> np.ndarray:
    """A structuring element approximating a ball of ``radius_mm`` on an anisotropic grid.

    Working in millimetres rather than voxels keeps the shell comparable across voxel spacings: a
    fixed one-voxel element would reach much further through-plane on thick slices.
    """
    half_sizes = [int(np.ceil(radius_mm / zoom)) for zoom in zooms]
    offsets = np.ogrid[tuple(slice(-half, half + 1) for half in half_sizes)]
    squared_mm = sum((offset * zoom) ** 2 for offset, zoom in zip(offsets, zooms))
    return squared_mm <= radius_mm**2


class InstanceComponents(NamedTuple):
    """A binary mask's instances as `instance_components` finds them.

    ``labels`` holds each instance with the speckle joined to it; ``core_labels`` the same ids before
    the joining, so ``core_labels == id`` is the lesion alone, which its size is measured on (an
    instance keeps its id, a joined piece's id is absent from ``labels``). ``n_fragments`` counts the
    pieces each instance absorbed.
    """

    labels: np.ndarray
    core_labels: np.ndarray
    n_fragments: Counter


def instance_components(binary_mask: np.ndarray, config: Config, zooms: tuple[float, ...]) -> InstanceComponents:
    """A binary mask's instances: its connected components, without dilation, specks attached to the nearest
    instance within reach."""
    components = cc3d.connected_components(binary_mask, connectivity=26)
    labels, fragment_to_parent = _attach_fragments(components, tuple(zooms), config.fragment_bands_list)
    core_labels = np.where(labels == 0, 0, components)
    return InstanceComponents(labels, core_labels, Counter(fragment_to_parent.values()))


def source_components(instance_labels: np.ndarray) -> InstanceComponents:
    """The instances a source annotates one by one: no speckle to join."""
    labels = instance_labels.astype(np.uint32)
    return InstanceComponents(labels, labels, Counter())


def split_label_into_regions(
    binary_mask: np.ndarray,
    ts_array: np.ndarray,
    config: Config,
    region_to_index: dict[str, int],
    first_instance_id: int,
    zooms: tuple[float, ...],
    affine: np.ndarray,
    regions_list: list[str],
    relaxed_overlap_threshold: float | None,
    split: InstanceComponents,
) -> tuple[dict[tuple[str, ...], list[tuple[int, np.ndarray]]], list[dict[str, Any]], list[tuple[int, np.ndarray]]]:
    """Place one class's instances by the cascade.

    Returns ``(regions -> [(instance id, mask)], one record per instance, [(instance id, mask)] of those no region
    claims)``.
    """
    statistics = cc3d.statistics(split.labels)
    index_to_region = {index: region for region, index in region_to_index.items()}
    regions_to_instances: dict[tuple[str, ...], list[tuple[int, np.ndarray]]] = {}
    records_list: list[dict[str, Any]] = []
    dropped_list: list[tuple[int, np.ndarray]] = []
    instance_id = first_instance_id
    for component_id in range(1, int(split.labels.max()) + 1):
        bbox = statistics["bounding_boxes"][component_id]
        instance_crop = (split.labels[bbox] == component_id) & binary_mask[bbox]
        n_voxels = int(instance_crop.sum())
        if n_voxels == 0:
            continue  # an id vacated by _attach_fragments, its voxels now carried by the parent
        region_to_overlap = _instance_overlaps(instance_crop, ts_array[bbox], index_to_region, n_voxels)
        assignment = assign_instance(region_to_overlap, regions_list, config, relaxed_overlap_threshold)
        if assignment is None:
            assignment = assign_by_shell(instance_crop, bbox, ts_array, zooms, index_to_region, regions_list, config)
        regions, outcome = assignment if assignment else (None, "dropped")
        instance_mask = (split.labels == component_id) & binary_mask
        if regions is not None:
            regions_to_instances.setdefault(regions, []).append((instance_id, instance_mask))
        else:
            dropped_list.append((instance_id, instance_mask))
        core_crop = (split.core_labels[bbox] == component_id) & binary_mask[bbox]
        records_list.append(
            {
                "instance_id": instance_id,
                "outcome": outcome,
                "assigned_regions": list(regions) if regions else None,
                "n_voxels": n_voxels,
                **_instance_geometry(instance_crop, bbox, zooms, affine, core_crop),
                "n_fragments_attached": int(split.n_fragments.get(component_id, 0)),
                "overlap_total": round(sum(region_to_overlap.values()), 4),
                "overlaps": {region: round(overlap, 4) for region, overlap in region_to_overlap.items()},
            }
        )
        instance_id += 1
    return regions_to_instances, records_list, dropped_list


def records_without_regions(
    split: InstanceComponents,
    ids_list: list[int],
    first_instance_id: int,
    zooms: tuple[float, ...],
    affine: np.ndarray,
    localization: str | None,
) -> list[dict[str, Any]]:
    """Per-instance records for a localisation no region can refine: geometry, but no cascade."""
    records_list: list[dict[str, Any]] = []
    bboxes_list = ndimage.find_objects(split.labels.astype(np.int32, copy=False))
    for object_idx in sorted(ids_list):
        bbox = bboxes_list[object_idx - 1]
        instance_crop = split.labels[bbox] == object_idx
        core_crop = (split.core_labels[bbox] == object_idx) & instance_crop
        records_list.append(
            {
                "instance_id": first_instance_id + len(records_list),
                "object_idx": object_idx,
                "outcome": "annotated",
                "assigned_regions": None,
                "annotated_localization": localization,
                "n_voxels": int(instance_crop.sum()),
                **_instance_geometry(instance_crop, bbox, zooms, affine, core_crop),
                "n_fragments_attached": int(split.n_fragments.get(object_idx, 0)),
                "overlap_total": 0.0,
                "overlaps": {},
            }
        )
    return records_list
