"""The audit of the AbdomenAtlas 3.0 release (App. B.1 of the paper): which scans leave the dataset, and which keep the
union of their copies' lesion masks. Writes the decisions CSV `abdomenatlas.py` applies; the one it ships,
`data/abdomenatlas_decisions.csv`, is this audit's output. It takes hours (16 processes).

It reads the raw release only (CTs, masks, IID split files, metadata CSV), on the grid the converter writes: the CT in
RAS, each mask through `load_on_ct_grid`. Every stage caches its result in the work directory, so a rerun resumes: the
correlations and the lesion checks per pair or per scan, the other stages whole, so delete the work directory after
changing a setting.

1. **Copies.** Scans with the same shape and voxel size are compared by the mean absolute difference of their CTs on
   every 4th voxel. Below 5 HU they are copies of one CT (identical, or within the rounding of a reorientation). From 5
   to 100 HU they are the same exam if their bone (above 300 HU) overlaps at Dice >= 0.9, else probably the same
   patient.
2. **Image search**, over the scans with lesions (metadata counts), for pairs in two splits. The liver and the kidneys
   (release masks) must agree within 15 % in volume, on at least two organs that neither scan cuts. Their CTs at 4 mm
   are aligned by phase correlation, then compared by the Pearson correlation on the body: from 0.9 the same exam, from
   0.7 probably the same patient, from 0.6 a grey zone. An earlier search, which took the organ volumes from
   TotalSegmentator rather than from the release's masks, found 8 links this one misses: they are kept as
   `EARLIER_LINKS`.
3. **Decisions.** Linked scans form patient groups, links followed transitively. A group with a test scan keeps only
   its test scans; one with a val scan drops its train scans. Of the copies left, every test copy stays, else the lowest
   BDMAP ID, with the union of its copies' lesion masks. A train / val scan also leaves when lesion masks of two organs
   share more than 10 voxels (on the unioned masks), or when a lesion mask whose header the converter replaces lies
   mostly outside its organ.
"""

import csv
import itertools
import json
from collections import defaultdict
from collections.abc import Callable
from multiprocessing.pool import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.orientations import io_orientation
from scipy import ndimage

from lesioncompass.convert.abdomenatlas import draw_splits, load_on_ct_grid
from lesioncompass.convert.common import to_ras

LESION_TO_ORGANS = {
    "liver_lesion": ["liver"],
    "kidney_lesion": ["kidney_left", "kidney_right"],
    "pancreatic_lesion": ["pancreas"],
    "colon_lesion": ["colon"],
}
LESION_COUNT_COLUMNS = [f"number of {organ} lesion instances" for organ in ("liver", "pancreatic", "kidney", "colon")]
SEARCH_ORGANS = ["liver", "kidney_left", "kidney_right"]
COPY_MAX_HU = 5.0
LINK_MAX_HU = 100.0
SAME_EXAM_BONE_DICE = 0.9
BONE_MIN_HU = 300
BODY_MIN_HU = -150
SEARCH_WINDOW_HU = (-200, 300)
SEARCH_STEP_MM = 4.0
SEARCH_VOLUME_TOLERANCE = 0.15
CORRELATION_TO_TIER = [(0.9, "same_exam"), (0.7, "probable_patient"), (0.6, "grey_zone")]
MAX_SHARED_LESION_VOXELS = 10
SPLIT_RANK = {"test": 0, "val": 1, "train": 2}
EARLIER_LINKS = [
    ("BDMAP_00000250", "BDMAP_00001402", "probable_patient"),
    ("BDMAP_00001458", "BDMAP_00003456", "probable_patient"),
    ("BDMAP_00002393", "BDMAP_00004179", "probable_patient"),
    ("BDMAP_00002474", "BDMAP_00003678", "grey_zone"),
    ("BDMAP_00002480", "BDMAP_00003035", "probable_patient"),
    ("BDMAP_00002948", "BDMAP_00004216", "grey_zone"),
    ("BDMAP_00003678", "BDMAP_00004551", "grey_zone"),
    ("BDMAP_00004216", "BDMAP_00004744", "grey_zone"),
]


def ras_ct(case_dir: Path) -> np.ndarray:
    """The CT as the converter writes it: RAS, int16."""
    return np.asanyarray(to_ras(nib.load(case_dir / "ct.nii.gz"), np.int16).dataobj)


def ras_grid(case_dir: Path) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Shape and voxel size of the CT once in RAS, from its header alone."""
    nii = nib.load(case_dir / "ct.nii.gz")
    shape, zooms = [0, 0, 0], [0.0, 0.0, 0.0]
    for axis, (ras_axis, _) in enumerate(io_orientation(nii.affine)):
        shape[int(ras_axis)] = int(nii.shape[axis])
        zooms[int(ras_axis)] = round(float(nii.header.get_zooms()[axis]), 3)
    return tuple(shape), tuple(zooms)


def mask(case_dir: Path, structure: str) -> np.ndarray | None:
    """A release mask on the converter's grid; None when absent or empty."""
    path = case_dir / "segmentations" / f"{structure}.nii.gz"
    if not path.exists():
        return None
    data = np.asanyarray(load_on_ct_grid(path, nib.load(case_dir / "ct.nii.gz")).dataobj) > 0
    return data if data.any() else None


def cached(path: Path, compute: Callable[[], object]) -> object:
    """A stage's result, computed once and kept as JSON."""
    if not path.exists():
        path.write_text(json.dumps(compute()))
    return json.loads(path.read_text())


def cached_map(
    path: Path, function: Callable, items_list: list, key: Callable[[object], str], pool: Pool, chunksize: int
) -> list:
    """`function` over the items, kept per item under `key(item)` as JSON: a rerun computes only the new items."""
    key_to_result = json.loads(path.read_text()) if path.exists() else {}
    missing_list = [item for item in items_list if key(item) not in key_to_result]
    for item, result in zip(missing_list, pool.map(function, missing_list, chunksize=chunksize)):
        key_to_result[key(item)] = result
    path.write_text(json.dumps(key_to_result))
    return [key_to_result[key(item)] for item in items_list]


def save_thumbnail(case_dir: Path, folder: Path) -> None:
    """The CT on every 4th voxel."""
    path = folder / f"{case_dir.name}.npy"
    if not path.exists():
        np.save(path, ras_ct(case_dir)[::4, ::4, ::4])


def bone_dice(pair: tuple[Path, Path]) -> float:
    bone_a, bone_b = (ras_ct(case_dir) > BONE_MIN_HU for case_dir in pair)
    return round(float(2 * (bone_a & bone_b).sum() / max(1, bone_a.sum() + bone_b.sum())), 3)


def compare_copies(ids_lists: list[list[str]], input_dir: Path, thumbnails: Path, pool: Pool) -> list[dict]:
    """Every pair of scans on one grid: mean absolute HU difference of the thumbnails, and the bone Dice at full
    resolution for the pairs in the linking range."""
    rows_list = []
    for ids_list in ids_lists:
        id_to_thumbnail = {bdmap: np.load(thumbnails / f"{bdmap}.npy").astype(np.float32) for bdmap in ids_list}
        for a, b in itertools.combinations(ids_list, 2):
            mad = float(np.abs(id_to_thumbnail[a] - id_to_thumbnail[b]).mean())
            rows_list.append({"a": a, "b": b, "mad_hu": round(mad, 2)})
    linking_list = [row for row in rows_list if COPY_MAX_HU <= row["mad_hu"] < LINK_MAX_HU]
    pairs_list = [(input_dir / row["a"], input_dir / row["b"]) for row in linking_list]
    for row, dice in zip(linking_list, pool.map(bone_dice, pairs_list)):
        row["bone_dice"] = dice
    return rows_list


def search_features(case_dir: Path, folder: Path) -> dict:
    """Volume of each search organ (None when absent or cut by the scan), and the CT at 4 mm, saved in `folder`."""
    zooms = np.array(ras_grid(case_dir)[1])
    out = {"bdmap": case_dir.name}
    for organ in SEARCH_ORGANS:
        data = mask(case_dir, organ)
        if data is None:
            out[organ] = None
            continue
        box = ndimage.find_objects(data.astype(np.uint8))[0]
        cut = any(side.start == 0 or side.stop == size for side, size in zip(box, data.shape))
        out[organ] = None if cut else round(float(data.sum()) * float(np.prod(zooms)) / 1000, 1)
    window = np.clip(ras_ct(case_dir).astype(np.float32), *SEARCH_WINDOW_HU)
    small = ndimage.zoom(window, zooms / SEARCH_STEP_MM, order=1)
    np.save(folder / f"{case_dir.name}.npy", small.astype(np.float16))
    return out


def correlate(item: tuple[str, str, Path]) -> dict:
    """Pearson correlation of two CTs at 4 mm on the body, after the translation found by phase correlation."""
    a_id, b_id, folder = item
    a, b = (np.load(folder / f"{bdmap}.npy").astype(np.float32) for bdmap in (a_id, b_id))
    shape = [x + y for x, y in zip(a.shape, b.shape)]
    cross = np.fft.rfftn(a - a.mean(), shape) * np.conj(np.fft.rfftn(b - b.mean(), shape))
    peak = np.unravel_index(int(np.argmax(np.fft.irfftn(cross / (np.abs(cross) + 1e-6), shape))), shape)
    shift = [p if p < s // 2 else p - s for p, s in zip(peak, shape)]
    box_a = tuple(slice(max(0, d), min(a.shape[i], b.shape[i] + d)) for i, d in enumerate(shift))
    box_b = tuple(slice(max(0, -d), min(b.shape[i], a.shape[i] - d)) for i, d in enumerate(shift))
    if any(side.stop - side.start < 8 for side in box_a):
        return {"a": a_id, "b": b_id, "r": None}
    body = (a[box_a] > BODY_MIN_HU) | (b[box_b] > BODY_MIN_HU)
    if body.sum() <= 100:
        return {"a": a_id, "b": b_id, "r": None}
    return {"a": a_id, "b": b_id, "r": round(float(np.corrcoef(a[box_a][body], b[box_b][body])[0, 1]), 4)}


def search_pairs(features_list: list[dict], bdmap_to_split: dict[str, str]) -> list[tuple[str, str]]:
    """Pairs in two splits whose shared uncut search organs (at least two) agree within the volume tolerance."""
    ids_list = [f["bdmap"] for f in features_list]
    volumes = np.array(
        [[f[organ] if f[organ] is not None else np.nan for organ in SEARCH_ORGANS] for f in features_list]
    )
    pairs_list = []
    for i, j in itertools.combinations(range(len(ids_list)), 2):
        if bdmap_to_split[ids_list[i]] == bdmap_to_split[ids_list[j]]:
            continue
        both = ~np.isnan(volumes[i]) & ~np.isnan(volumes[j])
        if both.sum() < 2:
            continue
        relative = np.abs(volumes[i][both] - volumes[j][both]) / np.maximum(volumes[i][both], volumes[j][both])
        if relative.max() <= SEARCH_VOLUME_TOLERANCE:
            pairs_list.append((ids_list[i], ids_list[j]))
    return pairs_list


def find_links(
    input_dir: Path, work_dir: Path, bdmap_to_split: dict[str, str], metadata: pd.DataFrame, n_jobs: int
) -> dict[frozenset, str]:
    """Every link between two scans, with its tier: `identical`, `same_exam`, `probable_patient`, `grey_zone`."""
    case_dirs_list = [input_dir / bdmap for bdmap in sorted(bdmap_to_split)]
    thumbnails, search_cts = work_dir / "thumbnails", work_dir / "search_ct"
    thumbnails.mkdir(exist_ok=True)
    search_cts.mkdir(exist_ok=True)
    with Pool(n_jobs) as pool:
        grids = cached(work_dir / "grids.json", lambda: pool.map(ras_grid, case_dirs_list, chunksize=32))
        grid_to_ids = defaultdict(list)
        for case_dir, (shape, zooms) in zip(case_dirs_list, grids):
            grid_to_ids[(tuple(shape), tuple(zooms))].append(case_dir.name)
        same_grid_lists = [ids_list for ids_list in grid_to_ids.values() if len(ids_list) > 1]
        pool.starmap(save_thumbnail, [(input_dir / b, thumbnails) for ids in same_grid_lists for b in ids], chunksize=4)
        copies = cached(work_dir / "copies.json", lambda: compare_copies(same_grid_lists, input_dir, thumbnails, pool))

        counts = metadata[LESION_COUNT_COLUMNS].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1)
        with_lesions_list = sorted(metadata.loc[counts > 0, "BDMAP ID"])
        features_list = cached(
            work_dir / "search_features.json",
            lambda: pool.starmap(search_features, [(input_dir / bdmap, search_cts) for bdmap in with_lesions_list]),
        )
        pairs_list = [(a, b, search_cts) for a, b in search_pairs(features_list, bdmap_to_split)]
        scores = cached_map(
            work_dir / "search_scores.json", correlate, pairs_list, lambda item: f"{item[0]} {item[1]}", pool, 16
        )

    links = {}
    for row in copies:
        if row["mad_hu"] < COPY_MAX_HU:
            links[frozenset((row["a"], row["b"]))] = "identical"
        elif row["mad_hu"] < LINK_MAX_HU:
            tier = "same_exam" if row["bone_dice"] >= SAME_EXAM_BONE_DICE else "probable_patient"
            links[frozenset((row["a"], row["b"]))] = tier
    for row in scores:
        tier = next((name for floor, name in CORRELATION_TO_TIER if row["r"] is not None and row["r"] >= floor), None)
        if tier:
            links.setdefault(frozenset((row["a"], row["b"])), tier)
    return links


def groups(pairs_list: list[tuple[str, str]]) -> list[set[str]]:
    """Connected components of the pairs."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs_list:
        parent[find(a)] = find(b)
    root_to_members = defaultdict(set)
    for x in list(parent):
        root_to_members[find(x)].add(x)
    return list(root_to_members.values())


def lesion_defects(item: tuple[Path, list[Path]]) -> dict:
    """Lesion masks of two organs sharing voxels once unioned over the copies, and lesion masks whose header the
    converter replaces, with the share of them inside their organ."""
    case_dir, copy_dirs = item
    ct = nib.load(case_dir / "ct.nii.gz")
    label_to_mask, outside = {}, {}
    for label, organs_list in LESION_TO_ORGANS.items():
        found = [m for m in (mask(d, label) for d in [case_dir, *copy_dirs]) if m is not None]
        if found:
            label_to_mask[label] = np.logical_or.reduce(found)
        path = case_dir / "segmentations" / f"{label}.nii.gz"
        if (
            path.exists()
            and nib.load(path).shape == ct.shape
            and not np.allclose(nib.load(path).affine, ct.affine, atol=1e-3)
        ):
            own, organ = mask(case_dir, label), [mask(case_dir, o) for o in organs_list]
            organ = [o for o in organ if o is not None]
            if own is not None and organ:
                outside[label] = round(float((own & np.logical_or.reduce(organ)).sum() / own.sum()), 3)
    labels_list = sorted(label_to_mask)
    shared = {
        f"{a}+{b}": int((label_to_mask[a] & label_to_mask[b]).sum())
        for i, a in enumerate(labels_list)
        for b in labels_list[i + 1 :]
    }
    return {"bdmap": case_dir.name, "shared": {k: v for k, v in shared.items() if v}, "inside_organ": outside}


def decide(  # noqa: C901
    links: dict, bdmap_to_split: dict[str, str], input_dir: Path, work_dir: Path, n_jobs: int
) -> list[dict]:
    """The decisions rows, one per scan touched (see the module docstring)."""
    bdmap_to_tiers = defaultdict(set)
    for pair, tier in links.items():
        for bdmap in pair:
            bdmap_to_tiers[bdmap].add(tier)
    decision = {}
    for group in groups([tuple(pair) for pair in links]):
        anchor = min((bdmap_to_split[b] for b in group), key=SPLIT_RANK.get)
        anchors_list = sorted(b for b in group if bdmap_to_split[b] == anchor)
        for bdmap in group:
            if anchor != "train" and SPLIT_RANK[bdmap_to_split[bdmap]] > SPLIT_RANK[anchor]:
                tiers = ", ".join(sorted(bdmap_to_tiers[bdmap]))
                decision[bdmap] = ("drop", anchors_list, f"same_patient_as_{anchor}", f"links: {tiers}")
    for group in groups([tuple(pair) for pair, tier in links.items() if tier == "identical"]):
        kept_list = sorted(b for b in group if b not in decision)
        keepers_list = [b for b in kept_list if bdmap_to_split[b] == "test"] or kept_list[:1]
        for bdmap in kept_list:
            if bdmap in keepers_list:
                copies = sorted(group - {bdmap})
                decision[bdmap] = ("union", copies, "identical_copies", "lesion masks = union over the copies")
            else:
                decision[bdmap] = ("drop", keepers_list, "identical_copy", "")

    kept_with_lesions = []
    for bdmap in sorted(bdmap_to_split):
        if decision.get(bdmap, ("keep",))[0] == "drop":
            continue
        copy_dirs = [input_dir / c for c in (decision[bdmap][1] if bdmap in decision else [])]
        # A copy's lesion masks join the kept scan's, so a lesion file of either puts it under the check
        if any(
            p.name[: -len(".nii.gz")].endswith("_lesion")
            for d in [input_dir / bdmap, *copy_dirs]
            for p in d.glob("segmentations/*.nii.gz")
        ):
            kept_with_lesions.append((input_dir / bdmap, copy_dirs))
    with Pool(n_jobs) as pool:
        defects = cached_map(
            work_dir / "lesion_defects.json",
            lesion_defects,
            kept_with_lesions,
            lambda item: " ".join([item[0].name, *(copy_dir.name for copy_dir in item[1])]),
            pool,
            4,
        )
    for row in defects:
        bdmap = row["bdmap"]
        if bdmap_to_split[bdmap] == "test":
            continue
        overlaps = {pair: n for pair, n in row["shared"].items() if n > MAX_SHARED_LESION_VOXELS}
        outside = {label: share for label, share in row["inside_organ"].items() if share < 0.5}
        if overlaps:
            detail = "; ".join(f"{pair} share {n} voxels" for pair, n in overlaps.items())
            decision[bdmap] = ("drop", [], "overlapping_lesion_masks", detail)
        elif outside:
            detail = "; ".join(
                f"{label}: {share:.0%} inside the organ once on the CT grid" for label, share in outside.items()
            )
            decision[bdmap] = ("drop", [], "lesion_outside_its_organ", detail)

    return [
        {
            "bdmap_id": bdmap,
            "split": bdmap_to_split[bdmap],
            "action": action,
            "linked_bdmap_ids": " ".join(linked),
            "reason": reason,
            "detail": detail,
        }
        for bdmap, (action, linked, reason, detail) in sorted(decision.items())
    ]


def audit(
    raw_dir: Path,
    out_csv: Path,
    work_dir: Path,
    n_jobs: int = 16,
    splits_dir: Path | None = None,
    metadata_csv: Path | None = None,
) -> None:
    """Write the decisions CSV of the release ``raw_dir`` (its `BDMAP_*` folders); ``splits_dir`` and ``metadata_csv``
    default to `raw_dir/TrainTestIDS` and `raw_dir/AbdomenAtlas3.0MiniWithMeta.csv`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    bdmap_to_split = draw_splits(splits_dir or raw_dir / "TrainTestIDS")
    metadata = pd.read_csv(metadata_csv or raw_dir / "AbdomenAtlas3.0MiniWithMeta.csv")
    links = find_links(raw_dir, work_dir, bdmap_to_split, metadata, n_jobs)
    for a, b, tier in EARLIER_LINKS:
        links.setdefault(frozenset((a, b)), tier)
    (work_dir / "links.json").write_text(json.dumps([{"a": min(p), "b": max(p), "tier": t} for p, t in links.items()]))
    rows_list = decide(links, bdmap_to_split, raw_dir, work_dir, n_jobs)
    with out_csv.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows_list[0]))
        writer.writeheader()
        writer.writerows(rows_list)
    print(f"{len(links)} links, {len(rows_list)} decisions -> {out_csv}")
