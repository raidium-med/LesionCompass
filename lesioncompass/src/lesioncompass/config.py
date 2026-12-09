"""The method's settings: which classes get split, against which regions, with which tolerances.

`Config` is `configs/lesioncompass.yaml` after parsing, plus the `label_rules` that override it per class. A dataset
overlay (`configs/<dataset name>.yaml`) is deep-merged over the shared file, so an exception costs a few keys rather
than a copy of everything. The relaxed floor resolves in three steps: the rule's own override, then the profile's,
then the shared value.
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
TASK_KEYS = {"name", "regions", "region_groups", "run_if"}
LABEL_RULE_KEYS = {"labels", "tasks", "profile", "relaxed_overlap_threshold"}
CONFIG_KEYS = frozenset(
    """overlap_threshold second_region_threshold relaxed_overlap_threshold min_region_overlap fragments shell_mm
    min_shell_region_fraction size_nouns measurement_rounding_mm measured_separation keep_source_instances
    lesion_classes split_label_patterns skip_labels drop_labels finding region_groups tasks localizations label_rules
    label_aliases label_localizations groupings spread_lesions dropped_lesions relative_terms region_phrases""".split()
)


@dataclass
class GateConfig:
    """Run a task only when an earlier task found enough of a given structure."""

    task: str
    region: str
    min_voxels: int = 1000


@dataclass(frozen=True)
class FragmentBand:
    """A speck under ``below_mm3`` joins the nearest instance within ``max_distance_mm``; beyond, it stays an instance
    of its own, or is left out with ``discard``."""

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
    """What a specific set of classes is assigned against, and the profile (`profiles`) that words its prompts.

    ``overrides`` holds only the keys the rule sets: ``relaxed_overlap_threshold: null`` disables the tier, which
    inheriting the shared value would not.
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
    label_rules_list: list[LabelRule]
    split_label_patterns_list: list[str]
    skip_labels_list: list[str]
    drop_labels_list: list[str]
    keep_source_instances: bool
    lesion_classes_list: list[str]
    label_to_localization: dict[str, str]  # `label_localizations`, keyed lowercased
    region_to_phrases: dict[str, list[str]]
    name_to_profile: dict[str, AnatomyProfile]
    localization_to_spec: dict[str, dict[str, Any]]
    region_groups: dict[str, list[str]]
    region_to_organ: dict[str, str]  # the organ (profile name) of each region a localization or a rule gives one
    shell_mm: float
    min_shell_region_fraction: float
    overlap_threshold: float
    second_region_threshold: float | None
    relaxed_overlap_threshold: float | None
    min_region_overlap: float
    fragment_bands_list: list[FragmentBand]
    dropped_max_distance_mm: float

    def tasks_for_label(self, class_name: str) -> list[TaskConfig]:
        """The tasks a class is assigned against: its rule's, or the default set."""
        rule = self.rule_for_label(class_name)
        return self.tasks_list if rule is None else rule.tasks_list

    def regions_for_label(self, class_name: str) -> list[str]:
        return [region for task in self.tasks_for_label(class_name) for region in task.regions_list]

    def rule_for_label(self, class_name: str) -> LabelRule | None:
        return next((rule for rule in self.label_rules_list if rule.matches(class_name)), None)

    def relaxed_threshold_for(self, class_name: str, localization: str | None) -> float | None:
        """The relaxed tier's floor: the rule's override, else the profile's, else the shared value.

        A class naming its organ (``lesion_lung``), or localized in an organ with regions, has its candidates restricted
        to that organ's regions, so a low floor is safe; a bare ``lesion`` scored against every region would attach to
        whatever it grazes.
        """
        spec = self.localization_spec(localization)
        if spec is not None and spec.get("profile") and spec.get("region_group"):
            profile = self.profile_for_localization(localization)
        else:
            rule = self.rule_for_label(class_name)
            if rule is not None and "relaxed_overlap_threshold" in rule.overrides:
                return rule.overrides["relaxed_overlap_threshold"]
            profile = self.profile_for_label(class_name)
        floor = profile.relaxed_overlap_threshold
        return self.relaxed_overlap_threshold if floor is None else floor

    def localization_spec(self, localization: str | None) -> dict[str, Any] | None:
        return self.localization_to_spec.get(localization) if localization else None

    def canonical_localization(self, localization: str | None) -> str | None:
        return localization if localization in self.localization_to_spec else None

    def regions_for_localization(self, localization: str | None) -> list[str]:
        """The regions TotalSegmentator may refine a localization into, if any."""
        group = (self.localization_spec(localization) or {}).get("region_group")
        return list(self.region_groups.get(group, [])) if group else []

    def profile_for_localization(self, localization: str | None) -> AnatomyProfile:
        spec = self.localization_spec(localization) or {}
        return self.name_to_profile.get(spec.get("profile") or "generic") or AnatomyProfile()

    def localization_for_label(self, class_name: str) -> str | None:
        """The localization a dataset overlay gives every lesion of the class (`label_localizations`), or None.

        The source names the organ of such a class: its lesions are named from the localization's phrase and profile.
        """
        return self.label_to_localization.get(class_name.lower())

    def localization_scope(self, localization: str | None) -> str | None:
        """How much of its organ a localization's phrase names (`organ` or `part`); None if undeclared."""
        return (self.localization_spec(localization) or {}).get("scope")

    def localization_phrase(self, localization: str | None) -> str | None:
        """How to name a localization TotalSegmentator cannot refine; None means do not name it."""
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

    def should_split(self, class_name: str) -> bool:
        """A lesion class: its name matches `split_label_patterns`, and neither `skip_labels` nor `drop_labels`
        names it."""
        lowered = class_name.lower()
        if lowered in {label.lower() for label in self.skip_labels_list + self.drop_labels_list}:
            return False
        return any(pattern in lowered for pattern in self.split_label_patterns_list)

    def split_classes(self, labels_list: list[str]) -> list[str]:
        """The lesion classes among a scan's labels, in the order they are split in, which numbers the lesions: those
        `lesion_classes` lists first, in its order, then the others in alphabetical order."""
        order_list = [label.lower() for label in self.lesion_classes_list]
        classes_list = [label for label in labels_list if self.should_split(label)]
        return sorted(
            classes_list, key=lambda c: (order_list.index(c.lower()) if c.lower() in order_list else len(order_list), c)
        )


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


def _resolve_regions(where: str, spec: dict[str, Any], group_to_regions: dict[str, list[str]]) -> list[str]:
    """The regions a task or a grouping names directly, by group, or both: deduplicated, in order."""
    groups_list = spec.get("region_groups") or []
    unknown_list = [group for group in groups_list if group not in group_to_regions]
    if unknown_list:
        raise ValueError(
            f"{where}: unknown region groups {unknown_list}; defined groups are {sorted(group_to_regions)}"
        )
    grouped_list = [region for group in groups_list for region in group_to_regions[group]]
    regions_list = list(dict.fromkeys([*grouped_list, *(spec.get("regions") or [])]))
    if not regions_list:
        raise ValueError(f"{where} selects no region")
    return regions_list


def _parse_tasks(specs_list: list[dict[str, Any]], group_to_regions: dict[str, list[str]]) -> list[TaskConfig]:
    tasks_list = []
    for spec in specs_list:
        where = f"task {spec.get('name')!r}"
        _check_keys(where, spec, TASK_KEYS)
        gate = GateConfig(**spec["run_if"]) if spec.get("run_if") else None
        tasks_list.append(TaskConfig(spec["name"], _resolve_regions(where, spec, group_to_regions), gate))
    task_names_list = [task.name for task in tasks_list]
    for position, task in enumerate(tasks_list):
        if task.gate and task.gate.task not in task_names_list[:position]:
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
    group_to_regions: dict[str, list[str]],
) -> dict[str, list[Grouping]]:
    """`groupings`, keyed by profile name. A region no task segments is refused: it would cover nothing."""
    known = {region for task in tasks_list for region in task.regions_list}
    known |= {region for rule in label_rules_list for task in rule.tasks_list for region in task.regions_list}
    profile_to_groupings: dict[str, list[Grouping]] = {}
    for profile_name, entries_list in (raw or {}).items():
        _check_profile("groupings", profile_name)
        for entry in entries_list:
            _check_keys(f"groupings.{profile_name} entry {entry.get('phrase')!r}", entry, GROUPING_KEYS)
            regions_list = _resolve_regions(f"grouping {entry.get('phrase')!r}", entry, group_to_regions)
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


def _check_profile(where: str, name: str | None) -> None:
    if name and name not in PROFILE_CLASSES:
        raise ValueError(f"{where} names unknown profile {name!r}; known: {sorted(PROFILE_CLASSES)}")


def _section(raw: dict[str, Any], name: str, known: set[str]) -> dict[str, Any]:
    """A nested section of the config, refused when it holds a key nothing reads."""
    section = raw.get(name) or {}
    _check_keys(name, section, known)
    return section


def _parse_relative_terms(raw: dict[str, Any] | None) -> dict[str, dict[str, dict[str, float]]]:
    """`relative_terms`, keyed by profile: each profile's entry sets exactly the thresholds its terms read."""
    profile_to_terms: dict[str, dict[str, dict[str, float]]] = {}
    for name, sections in (raw or {}).items():
        _check_profile("relative_terms", name)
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


def _parse_label_rules(raw: dict[str, Any], group_to_regions: dict[str, list[str]]) -> list[LabelRule]:
    """The rules, with the overlay's `label_aliases` joined to the rule of the class each alias stands for."""
    for position, spec in enumerate(raw.get("label_rules") or []):
        _check_keys(f"label_rules[{position}]", spec, LABEL_RULE_KEYS)
        _check_profile(f"label_rules[{position}]", spec.get("profile"))
    label_rules_list = [
        LabelRule(
            labels_list=list(spec["labels"]),
            tasks_list=_parse_tasks(spec["tasks"], group_to_regions),
            profile=spec.get("profile"),
            overrides={key: _optional_float(spec[key]) for key in ("relaxed_overlap_threshold",) if key in spec},
        )
        for spec in (raw.get("label_rules") or [])
    ]
    label_to_rule_index: dict[str, int] = {}
    for position, rule in enumerate(label_rules_list):
        for label in rule.labels_list:
            if label.lower() in label_to_rule_index:
                raise ValueError(
                    f"Label {label!r} is claimed by two rules ({label_to_rule_index[label.lower()]} and {position})"
                )
            label_to_rule_index[label.lower()] = position
    for alias, label in (raw.get("label_aliases") or {}).items():
        if str(label).lower() not in label_to_rule_index:
            raise ValueError(f"label_aliases: {alias!r} -> {label!r}, which no rule claims")
        if str(alias).lower() in label_to_rule_index:
            raise ValueError(
                f"label_aliases: {alias!r} already belongs to rule {label_to_rule_index[str(alias).lower()]}"
            )
        position = label_to_rule_index[str(label).lower()]
        label_rules_list[position].labels_list.append(str(alias))
        label_to_rule_index[str(alias).lower()] = position
    return label_rules_list


def _parse_localizations(
    raw: dict[str, Any], group_to_regions: dict[str, list[str]]
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    localization_to_spec = {name: dict(spec or {}) for name, spec in (raw.get("localizations") or {}).items()}
    for name, spec in localization_to_spec.items():
        _check_keys(f"localizations.{name}", spec, LOCALIZATION_KEYS)
        _check_profile(f"localizations.{name}", spec.get("profile"))
        if spec.get("region_group") and spec["region_group"] not in group_to_regions:
            raise ValueError(f"localizations.{name}: unknown region group {spec['region_group']!r}")
        if spec.get("scope") not in (None, *SCOPES):
            raise ValueError(f"localizations.{name} has scope {spec['scope']!r}; known: {list(SCOPES)}")
    label_to_localization = {
        str(label).lower(): str(localization) for label, localization in (raw.get("label_localizations") or {}).items()
    }
    unknown_list = sorted(set(label_to_localization.values()) - set(localization_to_spec))
    if unknown_list:
        raise ValueError(f"label_localizations names unknown localizations {unknown_list}")
    return localization_to_spec, label_to_localization


def parse_config(raw: dict[str, Any]) -> Config:
    _check_keys("the config", raw, CONFIG_KEYS)
    group_to_regions = {name: list(regions) for name, regions in (raw.get("region_groups") or {}).items()}
    tasks_list = _parse_tasks(raw["tasks"], group_to_regions)
    label_rules_list = _parse_label_rules(raw, group_to_regions)
    localization_to_spec, label_to_localization = _parse_localizations(raw, group_to_regions)

    finding_list = raw["finding"]
    if isinstance(finding_list, str):
        finding_list = [finding_list, f"{finding_list}s"]
    separation = _section(raw, "measured_separation", {"min_mm"})
    spread = _section(raw, "spread_lesions", {"min_regions", "min_overlap", "min_cover"})
    dropped = _section(raw, "dropped_lesions", {"max_distance_mm"})
    region_to_phrases = _phrases_map(raw.get("region_phrases"))
    # Every profile shares the config's vocabulary; its own defaults decide what it emits from it.
    vocabulary = {
        "region_to_phrases": region_to_phrases,
        "size_nouns_list": [SizeNoun(**band) for band in (raw.get("size_nouns") or [])],
        "finding_singular": finding_list[0],
        "finding_plural": finding_list[1],
        "measurement_rounding_mm": raw.get("measurement_rounding_mm"),
        "separation_min_mm": separation.get("min_mm"),
        "spread_min_regions": spread.get("min_regions"),
        "spread_min_overlap": spread.get("min_overlap"),
        "spread_min_cover": spread.get("min_cover"),
    }
    profile_to_groupings = _parse_groupings(raw.get("groupings"), tasks_list, label_rules_list, group_to_regions)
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
            region_to_organ.update(dict.fromkeys(group_to_regions.get(spec["region_group"], []), spec["profile"]))
    for rule in label_rules_list:
        if rule.profile:
            region_to_organ.update(
                dict.fromkeys((r for task in rule.tasks_list for r in task.regions_list), rule.profile)
            )
    return Config(
        tasks_list=tasks_list,
        label_rules_list=label_rules_list,
        split_label_patterns_list=[pattern.lower() for pattern in raw["split_label_patterns"]],
        skip_labels_list=list(raw.get("skip_labels") or []),
        drop_labels_list=list(raw.get("drop_labels") or []),
        keep_source_instances=bool(raw["keep_source_instances"]),
        lesion_classes_list=list(raw.get("lesion_classes") or []),
        label_to_localization=label_to_localization,
        region_to_phrases=region_to_phrases,
        name_to_profile=name_to_profile,
        localization_to_spec=localization_to_spec,
        region_groups=group_to_regions,
        region_to_organ=region_to_organ,
        shell_mm=float(raw["shell_mm"]),
        min_shell_region_fraction=float(raw["min_shell_region_fraction"]),
        overlap_threshold=float(raw["overlap_threshold"]),
        second_region_threshold=_optional_float(raw["second_region_threshold"]),
        relaxed_overlap_threshold=_optional_float(raw["relaxed_overlap_threshold"]),  # `null` disables the tier
        min_region_overlap=float(raw["min_region_overlap"]),
        fragment_bands_list=_parse_fragment_bands(raw.get("fragments") or []),
        dropped_max_distance_mm=float(dropped.get("max_distance_mm", 10.0)),
    )


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def overlay_path(dataset_name: str) -> Path | None:
    """A dataset's overlay, ``configs/<dataset name>.yaml``, if there is one."""
    candidate = CONFIGS_DIR / f"{dataset_name}.yaml"
    return candidate if candidate.exists() else None


def load_raw_config(dataset_name: str) -> dict[str, Any]:
    """The shared config with the dataset's overlay merged over it, as read from YAML."""
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text()) or {}
    overlay = overlay_path(dataset_name)
    if overlay is not None:
        raw = merge_configs(raw, yaml.safe_load(overlay.read_text()) or {})
    return raw


def load_config(dataset_name: str) -> Config:
    if overlay_path(dataset_name) is None:
        logger.warning(f"No overlay configs/{dataset_name}.yaml: {dataset_name} gets the shared settings only")
    return parse_config(load_raw_config(dataset_name))
