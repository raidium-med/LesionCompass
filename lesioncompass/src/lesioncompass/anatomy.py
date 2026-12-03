"""The anatomy stage: run the TotalSegmentator tasks a scan's lesion classes need, and keep one mask per scan.

The expensive stage, and the reason the method has two. Each scan is segmented once, the regions its classes need are
merged into one multilabel mask, and the build reads only that mask, with no GPU. The anatomy directory holds:

```
<anatomy>/region_indices.json   # region -> its value in the masks; append-only, so a mask never changes meaning
<anatomy>/<scan_id>.nii.gz      # the merged mask, on the scan's grid
<anatomy>/<scan_id>.regions.json  # the regions its run was asked for
```

Which tasks run is derived per scan from the classes it carries: a liver lesion class runs `liver_segments` alone, a
lung one `total` restricted to the five lobes, and a class named from its organ alone (the pancreas) none.
"""

import json
import logging
import multiprocessing as mp
import traceback
from collections import Counter
from pathlib import Path
from queue import Empty

import nibabel as nib
import numpy as np
from tqdm import tqdm

from lesioncompass.config import Config, GateConfig, TaskConfig
from lesioncompass.source import read_scans, scan_labels, volume_path

logger = logging.getLogger(__name__)

REGION_INDICES_FILENAME = "region_indices.json"
REGIONS_SUFFIX = ".regions.json"  # beside each mask: the regions its run asked for
QUEUE_POLL_S = 60.0  # how often the stage checks its workers are still alive

# nnU-Net weight ids per TotalSegmentator task, mirroring `python_api.totalsegmentator` for CT. `total` at 1.5 mm is a
# five-model ensemble, `liver_segments` a single model; --fast swaps `total` for one 3 mm model. 298 is the 6 mm
# `total` model TotalSegmentator always runs first to crop, for a roi_subset and for `liver_segments` (liver).
TS_TASK_TO_WEIGHT_IDS = {"total": [291, 292, 293, 294, 295], "liver_segments": [570]}
TS_TASK_TO_FAST_WEIGHT_IDS = {"total": [297]}
TS_CROP_WEIGHT_ID = 298
TS_TASKS_WITHOUT_FAST = frozenset({"liver_segments"})


def sample_regions(config: Config, split_classes_list: list[str]) -> set[str]:
    """The regions a scan's mask must hold for these classes."""
    return {region for task in tasks_for_sample(config, split_classes_list) for region in task.regions_list}


def _recorded_regions(anatomy_dir: Path, scan_id: str) -> set[str] | None:
    record_path = anatomy_dir / f"{scan_id}{REGIONS_SUFFIX}"
    return set(json.loads(record_path.read_text())) if record_path.exists() else None


def anatomy_covers(anatomy_dir: Path, scan_id: str, regions: set[str]) -> bool:
    """Whether the mask of a scan exists and its run was asked for all of ``regions``."""
    if not (anatomy_dir / f"{scan_id}.nii.gz").exists():
        return False
    recorded = _recorded_regions(anatomy_dir, scan_id)
    return recorded is not None and regions <= recorded


def split_classes(config: Config, source_dir: Path, scan: dict) -> list[str]:
    """The scan's lesion classes, those the method splits into instances."""
    return [label for label in scan_labels(source_dir, scan) if config.should_split(label)]


def tasks_for_sample(config: Config, split_classes_list: list[str]) -> list[TaskConfig]:
    """The TotalSegmentator tasks to run on one scan, each once: the union of what its classes need.

    When two classes pull the same task with different region sets, the regions are unioned. A gate survives only if
    every contributor gated it, and a gate whose task is not in the scan's list is dropped, since running it would
    cost a whole extra inference pass just to decide whether to skip one. A class an overlay localises
    (`label_localizations`) pulls only the tasks producing its localisation's regions, ungated: none at all for a
    localisation named from its phrase alone.
    """
    name_to_regions: dict[str, dict[str, None]] = {}
    name_to_gate: dict[str, GateConfig | None] = {}
    for class_name in split_classes_list:
        localization = config.localization_for_label(class_name)
        class_tasks = (
            config.tasks_for_label(class_name)
            if localization is None
            else _tasks_producing(config, set(config.regions_for_localization(localization)))
        )
        for task in class_tasks:
            if task.name not in name_to_regions:
                name_to_regions[task.name] = {}
                name_to_gate[task.name] = task.gate
            name_to_regions[task.name].update(dict.fromkeys(task.regions_list))
            if task.gate is None:
                name_to_gate[task.name] = None
    selected = [TaskConfig(name, list(regions), name_to_gate[name]) for name, regions in name_to_regions.items()]
    for task in selected:
        if task.gate is not None and task.gate.task not in name_to_regions:
            task.gate = None
    # A gated task must run after the task it is gated on.
    return sorted(selected, key=lambda task: task.gate is not None)


def _tasks_producing(config: Config, wanted: set[str]) -> list[TaskConfig]:
    """The tasks segmenting any of ``wanted``, restricted to those regions and ungated."""
    tasks_list = []
    for task in _all_tasks(config):
        produced = [region for region in task.regions_list if region in wanted]
        if produced:
            tasks_list.append(TaskConfig(task.name, produced, None))
    return tasks_list


def _all_tasks(config: Config) -> list[TaskConfig]:
    """Every task the config can run: the default set and each rule's."""
    return config.tasks_list + [task for rule in config.label_rules_list for task in rule.tasks_list]


def _gate_region_index(task_name: str, region: str) -> int:
    from totalsegmentator.map_to_binary import class_map

    return next(index for index, name in class_map[task_name].items() if name == region)


def segment_volume(
    volume: nib.Nifti1Image, tasks_list: list[TaskConfig], region_to_index: dict[str, int], gpu_id: int, fast: bool
) -> nib.Nifti1Image:
    """Run the scan's tasks and merge the selected regions into one multilabel mask.

    No task -- every class of the scan is named from its organ alone, such as a scan with pancreatic lesions only --
    gives an empty mask: the build still needs one on the volume's grid.
    """
    if not tasks_list:
        return nib.Nifti1Image(np.zeros(volume.shape[:3], dtype=np.uint8), volume.affine)
    from totalsegmentator.map_to_binary import class_map
    from totalsegmentator.python_api import totalsegmentator

    name_to_output: dict[str, np.ndarray] = {}
    merged: np.ndarray | None = None
    affine = volume.affine
    for task in tasks_list:
        gate_mask: np.ndarray | None = None
        if task.gate is not None:
            gate_output = name_to_output.get(task.gate.task)
            if gate_output is None:
                logger.warning(f"Gate task {task.gate.task} did not run; skipping {task.name}")
                continue
            gate_mask = gate_output == _gate_region_index(task.gate.task, task.gate.region)
            if int(np.count_nonzero(gate_mask)) < task.gate.min_voxels:
                continue
        # TotalSegmentator accepts roi_subset only for the `total` task; a gated task's trigger region is
        # requested alongside the assignment regions.
        roi_subset = None
        if task.name.startswith("total"):
            gate_regions = [t.gate.region for t in tasks_list if t.gate and t.gate.task == task.name]
            roi_subset = list(dict.fromkeys(task.regions_list + gate_regions))
        segmentation = totalsegmentator(
            input=volume,
            output=None,
            ml=True,
            task=task.name,
            roi_subset=roi_subset,
            fast=fast,
            device=f"gpu:{gpu_id}",
            quiet=True,
        )
        output = np.asanyarray(segmentation.dataobj)
        if gate_mask is not None:
            # A gated task segments a crop grown around its trigger structure and spills past it; confining it keeps
            # those voxels from overwriting the neighbouring regions.
            output = np.where(gate_mask, output, 0)
        name_to_output[task.name] = output
        affine = segmentation.affine
        if merged is None:
            merged = np.zeros(output.shape, dtype=np.uint8 if len(region_to_index) < 256 else np.uint16)
        local_name_to_index = {name: index for index, name in class_map[task.name].items()}
        for region in task.regions_list:
            merged[output == local_name_to_index[region]] = region_to_index[region]
    if merged is None:
        raise RuntimeError("No TotalSegmentator task produced an output")
    return nib.Nifti1Image(merged, affine=affine)


def _worker(
    gpu_id: int,
    jobs: list[tuple[str, str, list[str]]],
    anatomy_dir: Path,
    config: Config,
    region_to_index: dict[str, int],
    fast: bool,
    queue: "mp.Queue[tuple[str, str, str]]",
) -> None:
    for scan_id, path, classes in jobs:
        tmp_paths_list = [anatomy_dir / f".{scan_id}.tmp.nii.gz", anatomy_dir / f".{scan_id}{REGIONS_SUFFIX}.tmp"]
        try:
            sample_tasks = tasks_for_sample(config, classes)
            merged = segment_volume(nib.load(path), sample_tasks, region_to_index, gpu_id, fast)
            # Both written aside, then renamed mask first: a crash leaves no half-written file.
            nib.save(merged, tmp_paths_list[0])
            regions_list = sorted({region for task in sample_tasks for region in task.regions_list})
            tmp_paths_list[1].write_text(json.dumps(regions_list))
            tmp_paths_list[0].replace(anatomy_dir / f"{scan_id}.nii.gz")
            tmp_paths_list[1].replace(anatomy_dir / f"{scan_id}{REGIONS_SUFFIX}")
            queue.put(("OK", scan_id, ""))
        except Exception:  # reported to the parent, which counts the failures
            for tmp_path in tmp_paths_list:
                tmp_path.unlink(missing_ok=True)
            queue.put(("ERR", scan_id, traceback.format_exc()))


def _prefetch_weights(config: Config, fast: bool) -> None:
    """Download the nnU-Net weights before forking: two workers reaching an absent checkpoint at once race on
    TotalSegmentator's shared download file."""
    from totalsegmentator.libs import download_pretrained_weights

    weight_ids: list[int] = [TS_CROP_WEIGHT_ID]
    for task in _all_tasks(config):
        fast_ids = TS_TASK_TO_FAST_WEIGHT_IDS.get(task.name) if fast else None
        ids = fast_ids if fast_ids is not None else TS_TASK_TO_WEIGHT_IDS.get(task.name)
        if ids is None:
            logger.warning(f"No known weight ids for task {task.name}; run once with a single GPU to warm the cache")
            continue
        weight_ids.extend(ids)
    for task_id in dict.fromkeys(weight_ids):
        download_pretrained_weights(task_id)


def build_region_to_index(config: Config, existing: dict[str, int] | None = None) -> dict[str, int]:
    """Every region a task produces, with a unique value in the merged masks, checked against TotalSegmentator.

    New regions are appended to what the directory already assigned, never renumbered: the masks store these values.
    """
    from totalsegmentator.map_to_binary import class_map

    region_to_index: dict[str, int] = dict(existing or {})
    for task in _all_tasks(config):
        known = set(class_map[task.name].values())
        unknown_list = [region for region in task.regions_list if region not in known]
        if unknown_list:
            raise ValueError(f"Regions absent from the TotalSegmentator '{task.name}' task: {unknown_list}")
        if task.gate is not None and task.gate.region not in set(class_map[task.gate.task].values()):
            raise ValueError(f"Gate region {task.gate.region} absent from the '{task.gate.task}' task")
        for region in task.regions_list:
            if region not in region_to_index:
                region_to_index[region] = max(region_to_index.values(), default=0) + 1
    return region_to_index


def read_region_to_index(anatomy_dir: Path) -> dict[str, int]:
    path = anatomy_dir / REGION_INDICES_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `lesioncompass anatomy` first, or download the anatomy masks")
    return json.loads(path.read_text())


def run_anatomy(
    source_dir: Path,
    anatomy_dir: Path,
    config: Config,
    splits_list: list[str],
    gpus_list: list[int],
    fast: bool,
    limit: int | None = None,
) -> None:
    unsupported = [task.name for task in _all_tasks(config) if fast and task.name in TS_TASKS_WITHOUT_FAST]
    if unsupported:
        raise ValueError(f"TotalSegmentator tasks {unsupported} do not support --fast")
    anatomy_dir.mkdir(parents=True, exist_ok=True)
    indices_path = anatomy_dir / REGION_INDICES_FILENAME
    existing = json.loads(indices_path.read_text()) if indices_path.exists() else None
    region_to_index = build_region_to_index(config, existing)
    indices_path.write_text(json.dumps(region_to_index, indent=2))

    jobs: list[tuple[str, str, list[str]]] = []
    for scan in read_scans(source_dir, splits_list):
        classes = split_classes(config, source_dir, scan)
        if classes and not anatomy_covers(anatomy_dir, scan["scan_id"], sample_regions(config, classes)):
            jobs.append((scan["scan_id"], str(volume_path(source_dir, scan["scan_id"])), classes))
    if limit is not None:
        jobs = jobs[:limit]
    task_counts = Counter(task.name for _, _, classes in jobs for task in tasks_for_sample(config, classes))
    logger.info(
        f"TotalSegmentator: {len(jobs)} volumes on {len(gpus_list)} GPUs; volumes per task: {dict(task_counts)}"
    )
    if not jobs:
        return
    _prefetch_weights(config, fast)
    per_gpu: list[list[tuple[str, str, list[str]]]] = [[] for _ in gpus_list]
    for i, job in enumerate(jobs):
        per_gpu[i % len(gpus_list)].append(job)
    queue: "mp.Queue[tuple[str, str, str]]" = mp.Queue()
    processes = [
        mp.Process(target=_worker, args=(gpu_id, per_gpu[i], anatomy_dir, config, region_to_index, fast, queue))
        for i, gpu_id in enumerate(gpus_list)
    ]
    for process in processes:
        process.start()
    n_errors = _collect_results(queue, processes, len(jobs))
    logger.info(f"TotalSegmentator done: {len(jobs) - n_errors}/{len(jobs)} succeeded")


def _collect_results(queue: "mp.Queue[tuple[str, str, str]]", processes: list[mp.Process], n_jobs: int) -> int:
    """How many volumes failed, once every worker has exited; raises when a worker died without reporting."""
    n_errors = n_received = 0
    with tqdm(total=n_jobs, desc="TotalSegmentator") as progress:
        while n_received < n_jobs:
            alive = any(process.is_alive() for process in processes)
            try:
                status, scan_id, payload = queue.get(timeout=QUEUE_POLL_S if alive else 1.0)
            except Empty:
                if alive:
                    continue
                break
            n_received += 1
            progress.update()
            if status == "ERR":
                n_errors += 1
                tqdm.write(f"ERR {scan_id}: {payload.splitlines()[-1]}")
    for process in processes:
        process.join()
    if n_received < n_jobs:
        exit_codes_list = [process.exitcode for process in processes]
        raise RuntimeError(
            f"{n_jobs - n_received} volumes unreported: a TotalSegmentator worker died ({exit_codes_list})"
        )
    return n_errors
