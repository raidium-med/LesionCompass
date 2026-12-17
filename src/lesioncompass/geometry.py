"""Where a lesion sits inside its organ and its region, for the relative wordings.

Pure computation on arrays, like `assignment`. The numbers are measured once per lesion and stored
in its record; which words they earn is the profile's call (`AnatomyProfile.relative_words`).
"""

from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage

# A connected part of the organ smaller than this share of the largest is a segmentation fragment.
FRAGMENT_SHARE = 0.2

# One position per patient axis, in `io_orientation` numbering: 0 = right, 1 = anterior, 2 = superior.
_NAME_TO_AXIS = {"right": 0, "anterior": 1, "superior": 2}


def _patient_axes(affine: np.ndarray, zooms: tuple[float, ...]) -> dict[int, tuple[int, float]]:
    """Patient axis -> ``(array axis, signed millimeters per index step)``: position = index * step."""
    return {
        int(patient_axis): (array_axis, zooms[array_axis] * float(flip))
        for array_axis, (patient_axis, flip) in enumerate(nib.io_orientation(affine))
    }


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """`binary_fill_holes` by labeling the background once: a component off the array border is a hole."""
    background, _ = ndimage.label(~mask)
    faces_list = [background.take(0, axis) for axis in range(3)] + [background.take(-1, axis) for axis in range(3)]
    outside = np.unique(np.concatenate([face.ravel() for face in faces_list]))
    return mask | ~np.isin(background, outside[outside > 0]) & (background > 0)


def _cut_sides(extent: tuple[slice, ...], box: tuple[slice, ...], shape: tuple[int, ...]) -> set[tuple[int, int]]:
    """The volume borders an extent of ``box`` reaches, as ``(array axis, -1 | 1)``: where the scan cuts it."""
    sides: set[tuple[int, int]] = set()
    for axis, (within, offset, size) in enumerate(zip(extent, box, shape)):
        if offset.start + within.start == 0:
            sides.add((axis, -1))
        if offset.start + within.stop == size:
            sides.add((axis, 1))
    return sides


def _main_extent(mask: np.ndarray) -> tuple[slice, ...]:
    """The bounding box of a mask's largest connected component: a stray voxel does not move it."""
    components, n_components = ndimage.label(mask)
    largest = int(np.bincount(components.ravel())[1:].argmax()) + 1 if n_components > 1 else 1
    return ndimage.find_objects(components, max_label=largest)[largest - 1]


def _mid(values: np.ndarray) -> float:
    """The middle of an extent, read on the 2nd-98th percentiles so a stray voxel does not move it."""
    return float((np.percentile(values, 2) + np.percentile(values, 98)) / 2)


def measure_geometry(
    instances_list: list[tuple[int, np.ndarray, tuple[str, ...], list[list[int]]]],
    class_mask: np.ndarray,
    ts_array: np.ndarray,
    region_to_index: dict[str, int],
    zooms: tuple[float, ...],
    affine: np.ndarray,
) -> dict[int, dict[str, Any]]:
    """Where each lesion sits in its organ and in its region, as ``{instance id: geometry}``.

    The organ is the candidate regions plus the class's lesions, holes filled: TotalSegmentator carves a tumor out
    of the parenchyma, and a lesion must not make its own surface. A distance transform of it gives depths and
    distances to its surface. Positions are read on patient axes, whatever the storage orientation.

    Each geometry holds, distances in mm:

    - ``surface_mm``: from the lesion to the organ surface (pleura, capsule);
    - ``depth_rel``: depth of the centroid, 0 at the surface and 1 at the deepest point of its part of
      the organ (a lung, the liver), a part smaller than ``FRAGMENT_SHARE`` of the largest being measured as the
      largest; ``None`` when the scan cuts that part;
    - ``below_top_mm``: from the top of its part of the organ down to the centroid, ``None`` when the
      scan cuts that part at the top;
    - per axis ``right`` / ``anterior`` / ``superior``, for a lesion assigned to one region only
      (``None`` otherwise, or when the scan cuts the region on that axis): ``q_<axis>``, the centroid's
      quantile in its region (0.5 = middle, 1 = the far right / front / top), and ``offset_<axis>_mm``,
      its offset from the middle of the region.

    A part or region reaching the edge of the volume is measured against what the scan shows, not
    the organ, so its extent-relative values are withheld rather than misread. Reaching is judged on
    its largest connected component (a part is one already), so a stray TotalSegmentator voxel on a
    border slice withholds nothing.

    ``instances_list`` holds ``(instance id, full-volume mask, assigned regions, voxel bounding box)``,
    the box inclusive, as the record carries it.
    """
    region_to_code = {region: code for code, region in enumerate(region_to_index, 1)}
    lut = np.zeros(max(int(ts_array.max()), *region_to_index.values(), 0) + 1, np.uint8)
    for region, index in region_to_index.items():
        lut[index] = region_to_code[region]
    region_map_full = lut[ts_array]
    # Crop before combining: the NIfTI array is Fortran-ordered and the mask C-ordered, a full-volume op takes 5 s.
    in_regions = region_map_full > 0
    box_list = []
    for axis in range(3):
        others = tuple(a for a in range(3) if a != axis)
        extent = np.flatnonzero(in_regions.any(axis=others) | class_mask.any(axis=others))
        box_list.append(slice(max(int(extent[0]) - 1, 0), int(extent[-1]) + 2))
    box = tuple(box_list)
    region_map = np.ascontiguousarray(region_map_full[box])
    present = region_map > 0
    present |= class_mask[box]
    organ = _fill_holes(present)

    depth = ndimage.distance_transform_edt(organ, sampling=zooms)
    parts, _ = ndimage.label(organ)
    part_to_cut = {
        part: _cut_sides(extent, box, ts_array.shape) for part, extent in enumerate(ndimage.find_objects(parts), 1)
    }
    part_sizes = np.bincount(parts.ravel())
    part_sizes[0] = 0
    largest_part = int(part_sizes.argmax())
    axis_to_array_step = _patient_axes(affine, zooms)
    superior_axis, superior_step = axis_to_array_step[_NAME_TO_AXIS["superior"]]
    top_side = (superior_axis, 1 if superior_step > 0 else -1)

    part_to_facts: dict[int, tuple[float | None, float | None]] = {}  # part -> (max depth, highest position)
    region_to_positions: dict[str, list[np.ndarray] | None] = {}
    region_to_cut_axes: dict[str, set[int]] = {}
    id_to_geometry: dict[int, dict[str, Any]] = {}
    for instance_id, mask_full, regions, bbox_voxel in instances_list:
        # Read inside the lesion's bounding box: one pass over the organ per lesion cost more than the EDTs.
        full = tuple(slice(lower, upper + 1) for lower, upper in bbox_voxel)
        local = tuple(slice(f.start - b.start, f.stop - b.start) for f, b in zip(full, box))
        mask = mask_full[full]
        centroid = np.argwhere(mask).mean(axis=0) + [s.start for s in local]
        center = tuple(int(v) for v in np.clip(np.round(centroid), 0, np.array(organ.shape) - 1))
        part = int(parts[center]) or int(np.bincount(parts[local][mask]).argmax())
        # A detached TS fragment is too shallow to measure depth in: use the largest part instead.
        if part_sizes[part] < FRAGMENT_SHARE * part_sizes[largest_part]:
            part = largest_part
        if part not in part_to_facts:
            in_part = parts == part
            heights = np.nonzero(in_part.any(axis=tuple(a for a in range(3) if a != superior_axis)))[0] * superior_step
            part_to_facts[part] = (
                None if part_to_cut[part] else float(depth[in_part].max()),
                None if top_side in part_to_cut[part] else float(heights.max()),
            )
        max_depth, top = part_to_facts[part]
        axis_to_position = {
            axis: centroid[array_axis] * step for axis, (array_axis, step) in axis_to_array_step.items()
        }
        record: dict[str, Any] = {
            "surface_mm": round(float(depth[local][mask].min()), 2),
            "depth_rel": round(float(depth[center]) / max_depth, 3) if max_depth else None,
            # numpy's round (half-even) on an np.float64: a float() here would change the values written
            "below_top_mm": round(top - axis_to_position[_NAME_TO_AXIS["superior"]], 2) if top is not None else None,
        }
        region = regions[0] if len(regions) == 1 and regions[0] in region_to_code else None
        if region is not None and region not in region_to_positions:
            indices = np.nonzero(region_map == region_to_code[region])
            region_to_positions[region] = (
                [indices[axis_to_array_step[axis][0]] * axis_to_array_step[axis][1] for axis in range(3)]
                if len(indices[0])
                else None
            )
            if len(indices[0]):
                extent = _main_extent(region_map == region_to_code[region])
                region_to_cut_axes[region] = {axis for axis, _ in _cut_sides(extent, box, ts_array.shape)}
        positions_list = region_to_positions.get(region) if region is not None else None
        for name, axis in _NAME_TO_AXIS.items():
            if positions_list is None or axis_to_array_step[axis][0] in region_to_cut_axes.get(region, set()):
                record[f"q_{name}"] = record[f"offset_{name}_mm"] = None
                continue
            values = positions_list[axis]
            record[f"q_{name}"] = round(float((values < axis_to_position[axis]).mean()), 3)
            record[f"offset_{name}_mm"] = round(float(axis_to_position[axis] - _mid(values)), 2)
        id_to_geometry[instance_id] = record
    return id_to_geometry
