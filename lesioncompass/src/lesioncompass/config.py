"""The method's settings: which classes get split, against which regions, with which tolerances.

`Config` is `configs/lesioncompass.yaml` after parsing, plus the `label_rules` that override it per class. A dataset
overlay (`configs/<dataset name>.yaml`) is deep-merged over the shared file, so an exception costs a few keys rather
than a copy of everything.

Tolerances resolve in three steps: the rule's own override, then the anatomy profile's default, then the value here.
`profiles` holds the middle one.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from lesioncompass.profiles import PROFILE_CLASSES, AnatomyProfile, Grouping, SizeNoun, build_profile, region_phrases_in

logger = logging.getLogger(__name__)

CONFIGS_DIR = Path(__file__).parent / "configs"
DEFAULT_CONFIG_PATH = CONFIGS_DIR / "lesioncompass.yaml"
SCOPES = ("organ", "part")
LOCALIZATION_KEYS = {"phrase", "profile", "region_group", "scope"}
GROUPING_KEYS = {"phrase", "regions", "region_groups", "scope"}
LABEL_RULE_KEYS = {"labels", "tasks", "profile", "relaxed_overlap_threshold"}
CONFIG_KEYS = frozenset(
    """overlap_threshold second_region_threshold relaxed_overlap_threshold min_region_overlap fragments shell_mm
    min_shell_region_fraction size_nouns measurement_rounding_mm measured_separation connectivity max_merged_regions
    keep_source_instances lesion_classes split_label_patterns skip_labels drop_labels finding region_groups tasks
    localizations label_rules label_aliases label_localizations groupings spread_lesions dropped_lesions
    relative_terms region_phrases""".split()
)


@dataclass
class GateConfig:
    """Run a task only when an earlier task found enough of a given structure."""

    task: str
    region: str
    min_voxels: int = 1000


@dataclass(frozen=True)
class FragmentBand:
    """Annotation speckle under ``below_mm3`` joins the nearest instance within ``max_distance_mm``.

    Beyond it the piece stays an instance of its own, or, with ``discard``, is left out: a piece too small to be a
    lesion, alone, is a stray mark.
    """

    below_mm3: float
    max_distance_mm: float
    discard: bool = False


def _parse_fragment_bands(raw: list[dict[str, Any]]) -> list[FragmentBand]:
    bands_list = []
    for band in raw:
        _check_keys("fragments", band, {"below_mm3", "max_distance_mm", "beyond"})
        if band.get("beyond", "instance") not in ("instance", "discard"):
            raise ValueError(f"fragments: beyond must be 'instance' or 'discard', not {band['beyond']!r}")
        bands_list.append(
            FragmentBand(float(band["below_mm3"]), float(band["max_distance_mm"]), band.get("beyond") == "discard")
        )
    if [band.below_mm3 for band in bands_list] != sorted({band.below_mm3 for band in bands_list}):
        raise ValueError("fragments: bands must be listed by strictly increasing below_mm3")
    return bands_list


@dataclass
class TaskConfig:
    """One TotalSegmentator task and the regions taken from its output."""

    name: str
    regions_list: list[str]
    gate: GateConfig | None = None


@dataclass
class LabelRule:
    """What a specific set of classes is assigned against, and how its prompts are worded.

    ``overrides`` holds only the keys the rule actually sets, so "absent" and "set to null" stay distinguishable:
    ``relaxed_overlap_threshold: null`` disables the tier, which is not the same as inheriting the shared value.
    ``profile`` names the anatomy the class belongs to (`profiles`), which carries its wording and its default
    tolerances.
    """

    labels_list: list[str]
    tasks_list: list[TaskConfig]
    profile: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)

    def matches(self, class_name: str) -> bool:
        return class_name.lower() in {label.lower() for label in self.labels_list}


@dataclass
class Config:
    """Which classes to split, into which regions, with which tolerances."""

    tasks_list: list[TaskConfig]
    label_rules_list: list[LabelRule] = field(default_factory=list)
    split_label_patterns_list: list[str] = field(default_factory=lambda: ["lesion"])
    skip_labels_list: list[str] = field(default_factory=list)
    drop_labels_list: list[str] = field(default_factory=list)
    keep_source_instances: bool = False
    lesion_classes_list: list[str] = field(default_factory=list)
    # Overlay key `label_localizations`: a class whose every lesion sits in one localisation, keyed lowercased.
    label_to_localization: dict[str, str] = field(default_factory=dict)
    finding_singular: str = "lesion"
    finding_plural: str = "lesions"
    region_to_phrases: dict[str, list[str]] = field(default_factory=dict)
    name_to_profile: dict[str, AnatomyProfile] = field(default_factory=dict)
    localization_to_spec: dict[str, dict[str, Any]] = field(default_factory=dict)
    region_groups: dict[str, list[str]] = field(default_factory=dict)
    # The organ (profile name) each region belongs to, from the localisations and rules naming both.
    region_to_organ: dict[str, str] = field(default_factory=dict)
    shell_mm: float = 0.0
    min_shell_region_fraction: float = 0.10
    overlap_threshold: float = 0.5
    second_region_threshold: float | None = 0.35
    relaxed_overlap_threshold: float | None = 0.3
    min_region_overlap: float = 0.1
    fragment_bands_list: list[FragmentBand] = field(default_factory=list)
    connectivity: int = 26
    max_merged_regions: int = 2
    # A dropped lesion this close to its candidate regions counts in its organ's prompts; farther, it is ignored.
    dropped_max_distance_mm: float = 10.0

    def tasks_for_label(self, class_name: str) -> list[TaskConfig]:
        """The tasks a class is assigned against: its rule's, or the default set."""
        for rule in self.label_rules_list:
            if rule.matches(class_name):
                return rule.tasks_list
        return self.tasks_list

    def regions_for_label(self, class_name: str) -> list[str]:
        return [region for task in self.tasks_for_label(class_name) for region in task.regions_list]

    def rule_for_label(self, class_name: str) -> LabelRule | None:
        return next((rule for rule in self.label_rules_list if rule.matches(class_name)), None)

    def relaxed_threshold_for_label(self, class_name: str) -> float | None:
        """The relaxed tier depends on how much is known of the lesion's location before any segmentation runs.

        A class that names its organ (``lesion_lung``) restricts the candidates to that organ's regions, so a low
        floor is safe; a bare ``lesion`` scored against every region would attach to whatever it grazes.
        """
        rule = self.rule_for_label(class_name)
        if rule is not None and "relaxed_overlap_threshold" in rule.overrides:
            return rule.overrides["relaxed_overlap_threshold"]
        return self.profile_for_label(class_name).threshold("relaxed_overlap_threshold", self.relaxed_overlap_threshold)

    def relaxed_threshold_for(self, class_name: str, localization: str | None) -> float | None:
        """`relaxed_threshold_for_label`, unless a localisation names an organ with regions: it then restricts the
        candidates exactly as a class naming the organ does, so it gets that organ's floor."""
        spec = self.localization_spec(localization)
        if spec is not None and spec.get("profile") and spec.get("region_group"):
            profile = self.profile_for_localization(localization)
            return profile.threshold("relaxed_overlap_threshold", self.relaxed_overlap_threshold)
        return self.relaxed_threshold_for_label(class_name)

    def localization_spec(self, localization: str | None) -> dict[str, Any] | None:
        return self.localization_to_spec.get(localization) if localization else None

    def canonical_localization(self, localization: str | None) -> str | None:
        return localization if localization in self.localization_to_spec else None

    def regions_for_localization(self, localization: str | None) -> list[str]:
        """The regions TotalSegmentator may refine a localisation into, if any."""
        group = (self.localization_spec(localization) or {}).get("region_group")
        return list(self.region_groups.get(group, [])) if group else []

    def profile_for_localization(self, localization: str | None) -> AnatomyProfile:
        spec = self.localization_spec(localization) or {}
        return self.name_to_profile.get(spec.get("profile") or "generic") or AnatomyProfile()

    def localization_for_label(self, class_name: str) -> str | None:
        """The localisation a dataset overlay gives every lesion of the class (`label_localizations`), or None: the
        source names their organ, and they are named from the localisation's phrase and profile."""
        return self.label_to_localization.get(class_name.lower())

    def localization_scope(self, localization: str | None) -> str | None:
        """How much of its organ a localisation's phrase names (`organ` or `part`); None if undeclared."""
        return (self.localization_spec(localization) or {}).get("scope")

    def localization_phrase(self, localization: str | None) -> str | None:
        """How to name a localisation TotalSegmentator cannot refine; None means do not name it."""
        spec = self.localization_spec(localization)
        if spec is None:
            return None
        return spec.get("phrase") or (localization if spec.get("region_group") else None)

    def organ_regions(self, organ: str | None) -> list[str]:
        """Every region of an organ, in config order; empty for an organ no region belongs to."""
        return [region for region, owner in self.region_to_organ.items() if owner == organ]

    def profile_for_label(self, class_name: str) -> AnatomyProfile:
        rule = self.rule_for_label(class_name)
        name = rule.profile if rule is not None else None
        return self.name_to_profile.get(name or "generic") or AnatomyProfile()

    def region_phrases(self, region: str) -> list[str]:
        return region_phrases_in(self.region_to_phrases, region)

    def region_phrase(self, region: str) -> str:
        """The one name of a region, for the places that need exactly one: the first wording."""
        return self.region_phrases(region)[0]

    def should_drop(self, class_name: str) -> bool:
        """Classes left out entirely, typically aggregates the finer labels cover."""
        return class_name.lower() in {label.lower() for label in self.drop_labels_list}

    def should_split(self, class_name: str) -> bool:
        """A lesion class: its name matches `split_label_patterns`, and neither `skip_labels` nor `drop_labels`
        names it."""
        lowered = class_name.lower()
        if self.should_drop(class_name) or lowered in {label.lower() for label in self.skip_labels_list}:
            return False
        return any(pattern in lowered for pattern in self.split_label_patterns_list)

    def split_classes(self, labels_list: list[str]) -> list[str]:
        """The lesion classes among a scan's labels, in the order they are split in, which numbers the lesions: those
        `lesion_classes` lists first, in its order, then the others in alphabetical order."""
        order = [label.lower() for label in self.lesion_classes_list]
        classes = [label for label in labels_list if self.should_split(label)]
        return sorted(classes, key=lambda c: (order.index(c.lower()) if c.lower() in order else len(order), c))


def merge_configs(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """``overlay`` over ``base``: nested dicts recurse, lists and scalars are replaced, and an explicit ``null``
    overrides a value (it disables the relaxed tier, which inheriting would not)."""
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_regions(spec: dict[str, Any], region_groups: dict[str, list[str]]) -> list[str]:
    """A task names its regions directly, by group, or both: deduplicated, in order."""
    regions: dict[str, None] = {}
    for group in spec.get("region_groups") or []:
        if group not in region_groups:
            raise ValueError(f"Unknown region group {group!r}; defined groups are {sorted(region_groups)}")
        regions.update(dict.fromkeys(region_groups[group]))
    regions.update(dict.fromkeys(spec.get("regions") or []))
    if not regions:
        raise ValueError(f"Task {spec.get('name')!r} selects no region")
    return list(regions)


def _parse_tasks(specs_list: list[dict[str, Any]], region_groups: dict[str, list[str]]) -> list[TaskConfig]:
    tasks_list = [
        TaskConfig(
            name=spec["name"],
            regions_list=_resolve_regions(spec, region_groups),
            gate=GateConfig(**spec["run_if"]) if spec.get("run_if") else None,
        )
        for spec in specs_list
    ]
    task_names = [task.name for task in tasks_list]
    for position, task in enumerate(tasks_list):
        if task.gate and task.gate.task not in task_names[:position]:
            raise ValueError(f"Task {task.name} is gated on {task.gate.task}, which does not run before it")
    return tasks_list


def _phrases_map(raw: dict[str, Any] | None) -> dict[str, list[str]]:
    """`region_phrases` takes one wording or a list of them; a bare string is the one-entry case."""
    return {
        region: [phrases] if isinstance(phrases, str) else [str(phrase) for phrase in phrases]
        for region, phrases in (raw or {}).items()
    }


def _parse_groupings(
    raw: dict[str, Any] | None,
    tasks_list: list[TaskConfig],
    label_rules_list: list[LabelRule],
    region_groups: dict[str, list[str]],
) -> dict[str, list[Grouping]]:
    """`groupings`, keyed by profile name. A region no task segments is refused: it would cover nothing."""
    known = {region for task in tasks_list for region in task.regions_list}
    known |= {region for rule in label_rules_list for task in rule.tasks_list for region in task.regions_list}
    profile_to_groupings: dict[str, list[Grouping]] = {}
    for profile_name, entries_list in (raw or {}).items():
        if profile_name not in PROFILE_CLASSES:
            raise ValueError(f"groupings names unknown profile {profile_name!r}; known: {sorted(PROFILE_CLASSES)}")
        for entry in entries_list:
            _check_keys(f"groupings.{profile_name} entry {entry.get('phrase')!r}", entry, GROUPING_KEYS)
            regions_list = _resolve_regions(entry, region_groups)
            unknown_list = sorted(set(regions_list) - known)
            if unknown_list:
                raise ValueError(f"grouping {entry.get('phrase')!r} names regions no task segments: {unknown_list}")
            phrases = entry["phrase"]
            phrases_list = [phrases] if isinstance(phrases, str) else list(phrases)
            scope = entry.get("scope", "part")
            if scope not in SCOPES:
                raise ValueError(f"grouping {phrases_list[0]!r} has scope {scope!r}; known: {list(SCOPES)}")
            profile_to_groupings.setdefault(profile_name, []).append(Grouping(phrases_list, regions_list, scope))
    return profile_to_groupings


def _check_keys(where: str, mapping: dict[str, Any], known: set[str]) -> None:
    """Refuse a key nothing reads: a typo would otherwise be silently ignored."""
    unknown_list = sorted(set(mapping) - known)
    if unknown_list:
        raise ValueError(f"{where} has unknown keys {unknown_list}; known: {sorted(known)}")


def _section(raw: dict[str, Any], name: str, known: set[str]) -> dict[str, Any]:
    """A nested section of the config, refused when it holds a key nothing reads."""
    section = raw.get(name) or {}
    _check_keys(name, section, known)
    return section


def _parse_relative_terms(raw: dict[str, Any] | None) -> dict[str, dict[str, dict[str, float]]]:
    """`relative_terms`, keyed by profile: each profile's entry sets exactly the thresholds its terms read."""
    profile_to_terms: dict[str, dict[str, dict[str, float]]] = {}
    for name, sections in (raw or {}).items():
        if name not in PROFILE_CLASSES:
            raise ValueError(f"relative_terms names unknown profile {name!r}; known: {sorted(PROFILE_CLASSES)}")
        if not sections:
            continue
        needed = PROFILE_CLASSES[name].relative_threshold_paths()
        if not needed:
            raise ValueError(f"relative_terms.{name}: the {name} profile has no relative terms")
        if not all(isinstance(values, dict) for values in sections.values()):
            raise ValueError(f"relative_terms.{name}: each section must map keys to thresholds")
        given = {f"{section}.{key}" for section, values in sections.items() for key in values}
        if given != needed:
            raise ValueError(
                f"relative_terms.{name} must set exactly {sorted(needed)}: "
                f"missing {sorted(needed - given)}, unknown {sorted(given - needed)}"
            )
        profile_to_terms[name] = {section: dict(values) for section, values in sections.items()}
    return profile_to_terms


def _parse_label_rules(raw: dict[str, Any], region_groups: dict[str, list[str]]) -> list[LabelRule]:
    """The rules, with the overlay's `label_aliases` joined to the rule of the class each alias stands for."""
    for position, spec in enumerate(raw.get("label_rules") or []):
        _check_keys(f"label_rules[{position}]", spec, LABEL_RULE_KEYS)
    label_rules_list = [
        LabelRule(
            labels_list=list(spec["labels"]),
            tasks_list=_parse_tasks(spec["tasks"], region_groups),
            profile=spec.get("profile"),
            overrides={
                key: (None if spec[key] is None else float(spec[key]))
                for key in ("relaxed_overlap_threshold",)
                if key in spec
            },
        )
        for spec in (raw.get("label_rules") or [])
    ]
    unknown_profiles = {rule.profile for rule in label_rules_list} - set(PROFILE_CLASSES) - {None}
    if unknown_profiles:
        raise ValueError(f"Unknown profile {sorted(unknown_profiles)}; known: {sorted(PROFILE_CLASSES)}")
    claimed: dict[str, int] = {}
    for position, rule in enumerate(label_rules_list):
        for label in rule.labels_list:
            if label.lower() in claimed:
                raise ValueError(f"Label {label!r} is claimed by two rules ({claimed[label.lower()]} and {position})")
            claimed[label.lower()] = position
    for alias, label in (raw.get("label_aliases") or {}).items():
        if str(label).lower() not in claimed:
            raise ValueError(f"label_aliases: {alias!r} -> {label!r}, which no rule claims")
        if str(alias).lower() in claimed:
            raise ValueError(f"label_aliases: {alias!r} already belongs to rule {claimed[str(alias).lower()]}")
        position = claimed[str(label).lower()]
        label_rules_list[position].labels_list.append(str(alias))
        claimed[str(alias).lower()] = position
    return label_rules_list


def _parse_localizations(raw: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    localization_to_spec = {name: dict(spec or {}) for name, spec in (raw.get("localizations") or {}).items()}
    for name, spec in localization_to_spec.items():
        _check_keys(f"localizations.{name}", spec, LOCALIZATION_KEYS)
        if spec.get("scope") not in (None, *SCOPES):
            raise ValueError(f"localizations.{name} has scope {spec['scope']!r}; known: {list(SCOPES)}")
    label_to_localization = {
        str(label).lower(): str(localization) for label, localization in (raw.get("label_localizations") or {}).items()
    }
    unknown_list = sorted(set(label_to_localization.values()) - set(localization_to_spec))
    if unknown_list:
        raise ValueError(f"label_localizations names unknown localisations {unknown_list}")
    return localization_to_spec, label_to_localization


def parse_config(raw: dict[str, Any]) -> Config:
    _check_keys("the config", raw, CONFIG_KEYS)
    region_groups = {name: list(regions) for name, regions in (raw.get("region_groups") or {}).items()}
    tasks_list = _parse_tasks(raw["tasks"], region_groups)
    label_rules_list = _parse_label_rules(raw, region_groups)
    localization_to_spec, label_to_localization = _parse_localizations(raw)

    finding = raw.get("finding", ["lesion", "lesions"])
    if isinstance(finding, str):
        finding = [finding, f"{finding}s"]
    # `null` disables the relaxed tier entirely; absent means the 0.3 default.
    raw_relaxed = raw.get("relaxed_overlap_threshold", 0.3)
    separation = _section(raw, "measured_separation", {"min_mm"})
    spread = _section(raw, "spread_lesions", {"min_regions", "min_overlap", "min_cover"})
    dropped = _section(raw, "dropped_lesions", {"max_distance_mm"})
    # Every profile shares the config's vocabulary; its own defaults decide what it emits from it.
    vocabulary = {
        "region_to_phrases": _phrases_map(raw.get("region_phrases")),
        "size_nouns_list": [SizeNoun(**band) for band in (raw.get("size_nouns") or [])],
        "finding_singular": finding[0],
        "finding_plural": finding[1],
        "measurement_rounding_mm": raw.get("measurement_rounding_mm"),
        "separation_min_mm": separation.get("min_mm"),
        "spread_min_regions": spread.get("min_regions"),
        "spread_min_overlap": spread.get("min_overlap"),
        "spread_min_cover": spread.get("min_cover"),
    }
    profile_to_groupings = _parse_groupings(raw.get("groupings"), tasks_list, label_rules_list, region_groups)
    profile_to_terms = _parse_relative_terms(raw.get("relative_terms"))
    name_to_profile = {
        name: build_profile(
            name, **vocabulary, groupings_list=profile_to_groupings.get(name), relative_terms=profile_to_terms.get(name)
        )
        for name in PROFILE_CLASSES
    }
    region_to_organ: dict[str, str] = {}
    for spec in localization_to_spec.values():
        if spec.get("profile") and spec.get("region_group"):
            region_to_organ.update(dict.fromkeys(region_groups.get(spec["region_group"], []), spec["profile"]))
    for rule in label_rules_list:
        if rule.profile:
            region_to_organ.update(
                dict.fromkeys((r for task in rule.tasks_list for r in task.regions_list), rule.profile)
            )
    return Config(
        tasks_list=tasks_list,
        label_rules_list=label_rules_list,
        split_label_patterns_list=[pattern.lower() for pattern in raw.get("split_label_patterns", ["lesion"])],
        skip_labels_list=list(raw.get("skip_labels") or []),
        drop_labels_list=list(raw.get("drop_labels") or []),
        keep_source_instances=bool(raw.get("keep_source_instances", False)),
        lesion_classes_list=list(raw.get("lesion_classes") or []),
        label_to_localization=label_to_localization,
        finding_singular=finding[0],
        finding_plural=finding[1],
        region_to_phrases=_phrases_map(raw.get("region_phrases")),
        name_to_profile=name_to_profile,
        localization_to_spec=localization_to_spec,
        region_groups=region_groups,
        region_to_organ=region_to_organ,
        shell_mm=float(raw.get("shell_mm", 0.0)),
        min_shell_region_fraction=float(raw.get("min_shell_region_fraction", 0.10)),
        overlap_threshold=float(raw.get("overlap_threshold", 0.5)),
        second_region_threshold=(
            None if raw.get("second_region_threshold") is None else float(raw["second_region_threshold"])
        ),
        relaxed_overlap_threshold=None if raw_relaxed is None else float(raw_relaxed),
        min_region_overlap=float(raw.get("min_region_overlap", 0.1)),
        fragment_bands_list=_parse_fragment_bands(raw.get("fragments") or []),
        connectivity=int(raw.get("connectivity", 26)),
        max_merged_regions=int(raw.get("max_merged_regions", 2)),
        dropped_max_distance_mm=float(dropped.get("max_distance_mm", 10.0)),
    )


def overlay_path(dataset_name: str) -> Path | None:
    """A dataset's overlay, ``configs/<dataset name>.yaml``, if there is one."""
    candidate = CONFIGS_DIR / f"{dataset_name}.yaml"
    return candidate if candidate.exists() else None


def load_raw_config(dataset_name: str, config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """The shared config with the dataset's overlay merged over it, as read from YAML."""
    raw = yaml.safe_load(config_path.read_text()) or {}
    overlay = overlay_path(dataset_name)
    if overlay is not None:
        raw = merge_configs(raw, yaml.safe_load(overlay.read_text()) or {})
    return raw


def load_config(dataset_name: str, config_path: Path = DEFAULT_CONFIG_PATH) -> Config:
    if overlay_path(dataset_name) is None:
        logger.warning(f"No overlay configs/{dataset_name}.yaml: {dataset_name} gets the shared settings only")
    return parse_config(load_raw_config(dataset_name, config_path))
