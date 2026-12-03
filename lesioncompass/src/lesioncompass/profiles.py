"""Per-anatomy behaviour: which tolerances, which words.

A label rule names a profile, which carries the anatomy's wording and its default tolerances. Thresholds belong here
for the same reason the wording does: both follow from what is known of an anatomy. A class naming its organ restricts
the candidates to that organ's regions, so a low relaxed floor cannot make the cascade wander; a bare `lesion` scored
against every region has no such prior.

`AnatomyProfile` is the generic behaviour: one label per region set, no variants, shared thresholds. A subclass opts
into each wording family.
"""

import math
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Callable, ClassVar


@dataclass(frozen=True)
class PromptVariant:
    """One wording of one region group, with the axes it was built along.

    `prompt_variants` knows exactly which branch it is executing at each append; returning only the
    string threw that away, leaving a consumer to re-derive it by looking for "measuring" or
    "multiple" in the text. See `LABEL_CONTRACT.md` for what `wording` and `noun` mean downstream.
    """

    label: str
    wording: str
    noun: str


@dataclass(frozen=True)
class AggregatePrompt:
    """One coarse wording, with what it covers.

    Carries `regions_list` and `scope` where `PromptVariant` does not, because a fine label covers
    the region set the cascade assigned -- which its caller already holds -- while an aggregate has
    to say which groups it swept together.
    """

    label: str
    regions_list: list[str]
    scope: str
    wording: str
    noun: str
    sided: bool = False  # a side, "both" or a paired region: it needs every lesion's side
    side: str | None = None  # the side a side form names


def region_phrases_in(region_to_phrases: dict[str, list[str]], region: str) -> list[str]:
    """Every attested wording of a region, most frequent first; never empty.

    A region absent from the map falls back to its TotalSegmentator class name with the underscores
    blanked. That fallback is a *name*, not a wording anyone writes -- the corpus uses "lung upper
    lobe right" zero times -- which is why it is the single entry a region gets and never the base
    of further variants: there is nothing it could be a variant of.
    """
    return region_to_phrases.get(region) or [region.replace("_", " ")]


@dataclass(frozen=True)
class Grouping:
    """A named union of regions, declared in the config: "the right posterior section of the liver".

    ``phrases_list`` holds its attested wordings, the first leading; ``scope`` is declared, as for
    the built-in aggregates, because it names what the phrase asks for, not what a sample carries.
    """

    phrases_list: list[str]
    regions_list: list[str]
    scope: str


@dataclass(frozen=True)
class RelativeTerm:
    """One relative term of a profile: a measure, a cut with an undecided band around it, a word per side.

    - ``measure``: a geometry field (`relative.py`), or a function of the geometry and the regions.
    - ``cut`` / ``band``: a number, or a ``"<section>.<key>"`` path into the profile's `relative_terms`.
    - ``below`` / ``above``: the word on each side of the cut, or a function of the regions; ``None``
      for a side without one (the lesion then clearly lacks the term).
    - ``depth``: said before the noun ("subpleural nodule"); otherwise "the <word> part of".
    - ``requires``: a term whose word the lesion must have for this one to hold.
    - ``only_in``: the regions the term can be said in; elsewhere the lesion clearly lacks it.
    - ``within``: ``(measure, cut, band)``; below the cut the term is decided as usual, past it the
      lesion clearly lacks it, and in the band (or without the measure) it is undecided.
    - ``doubtful_beyond``: ``(measure, cut, band)``; from ``cut - band`` on, or without the measure, a
      clear "no" is undecided (a shallow lesion by the mediastinum, or in a group over two lobes, is not
      shown to be off-centre); a "yes" stands.
    """

    name: str
    measure: str | Callable[[dict[str, Any], tuple[str, ...]], float | None]
    cut: float | str
    band: float | str
    below: str | Callable[[tuple[str, ...]], str] | None = None
    above: str | Callable[[tuple[str, ...]], str] | None = None
    depth: bool = False
    requires: str | None = None
    only_in: frozenset[str] | None = None
    within: tuple[
        str | Callable[[dict[str, Any], tuple[str, ...]], float | None], float | str, float | str
    ] | None = None
    doubtful_beyond: tuple[
        str | Callable[[dict[str, Any], tuple[str, ...]], float | None], float | str, float | str
    ] | None = None

    def word(
        self, geometry: dict[str, Any], regions: tuple[str, ...], thresholds: dict[str, dict[str, float]]
    ) -> str | None:
        """The lesion's word, before ``requires``: ``""`` when it clearly has none, ``None`` when undecided."""
        if self.only_in is not None and not set(regions) <= self.only_in:
            return ""
        if self.within is not None:
            measure, cut, band = self.within
            value = geometry[measure] if isinstance(measure, str) else measure(geometry, regions)
            inside = _banded(value, _threshold(cut, thresholds), _threshold(band, thresholds), "in", "out")
            if inside != "in":
                return None if inside is None else ""
        value = geometry[self.measure] if isinstance(self.measure, str) else self.measure(geometry, regions)
        below = self.below(regions) if callable(self.below) else self.below
        above = self.above(regions) if callable(self.above) else self.above
        word = _banded(value, _threshold(self.cut, thresholds), _threshold(self.band, thresholds), below, above)
        if word == "" and self.doubtful_beyond is not None:
            measure, cut, band = self.doubtful_beyond
            doubt = geometry[measure] if isinstance(measure, str) else measure(geometry, regions)
            if doubt is None or doubt >= _threshold(cut, thresholds) - _threshold(band, thresholds):
                return None
        return word


def _threshold(value: float | str, thresholds: dict[str, dict[str, float]]) -> float:
    if isinstance(value, str):
        section, key = value.split(".")
        return thresholds[section][key]
    return value


@dataclass
class SizeNoun:
    """A finding noun and the size band it applies to, in millimetres.

    Radiologists rarely write "lesion": they name the finding by its size, and the boundary is
    sharp enough to derive. Over the 740 RexGrounding-CT findings carrying a measurement,
    "nodule" never exceeds 27 mm (median 5) while "mass" sits at a median of 46 -- hence the two
    bands declared in `size_nouns`, whose only job is to keep that boundary a config value rather
    than an `if size < 30` buried in the naming code.

    Bands are half-open (``min_mm <= size < max_mm``) so they tile without gap or overlap, and
    ``max_mm: None`` is the open-ended last one. See `AnatomyProfile.finding_nouns` for the
    conservative rule that applies them: every lesion of a group must fall in the same band.
    """

    noun: str
    plural: str
    min_mm: float = 0.0
    max_mm: float | None = None

    def covers(self, size_mm: float) -> bool:
        return self.min_mm <= size_mm < (self.max_mm if self.max_mm is not None else float("inf"))


@dataclass
class AnatomyProfile:
    """What a lesion class inherits from the anatomy it lives in.

    Selection and vocabulary:

    - ``name`` is the string a `label_rules` or `localizations` entry uses to ask for this profile,
      and the key it is registered under in `PROFILE_CLASSES`.
    - ``region_to_phrases`` overrides TotalSegmentator's class names. A region absent from it falls
      back to its class name with the underscores blanked. A region may carry several attested wordings;
      the first is its name wherever one name is needed, and the rest are emitted as labels of their
      own only under ``emits_attested_variants``.
    - ``organ`` is the parent structure the regions belong to: the side and "both" forms and "lesions
      in the <organ>" are built from it ("the right lung", "both lungs"). The liver has no sides, and
      its coarser forms come from its `groupings` instead.
    - ``organ_adjective`` gives the noun-final coarse form ("pulmonary nodule"). The corpus attests
      the adjective and not the organ name: "left lung nodule" appears once in 7180 findings.
    - ``finding_singular`` / ``finding_plural`` are the generic noun, used when size says nothing;
      ``size_nouns_list`` may add a size-derived one beside it.
    - ``multiple_from`` is the instance count from which "multiple lesions in ..." is also emitted.
    - ``measurement_rounding_mm`` is the step a `measuring` prompt rounds to, and
      ``separation_min_mm`` is the gap from which a size tells two lesions of one group apart
      (`separating_variants`).
    - ``groupings_list`` holds the aggregates the config declares for this anatomy (`groupings`),
      on top of the built-in side forms.
    - ``spread_min_regions`` / ``spread_min_overlap`` / ``spread_min_cover``: see `spread_grouping`.
    - ``relative_terms`` holds the thresholds of the relative wordings, per term; empty means none.

    Tolerances -- ``overlap_threshold``, ``relaxed_overlap_threshold``, ``shell_mm``. ``None`` here
    means "this profile states nothing", so the shared config value applies; it does not mean zero
    or disabled. Downstream the same ``None`` on the relaxed floor *does* disable the tier, which is
    why a per-rule override travels as `_INHERIT` rather than None.

    The ``emits_*`` switches are False -- but ``emits_organ_phrase``, which only matters once
    ``emits_aggregates`` is on: this class is the generic behaviour, one label per region set, no
    variants. A subclass opts into one switch at a time.
    """

    name: str = "generic"
    organ: str | None = None
    organ_adjective: str | None = None
    region_to_phrases: dict[str, list[str]] = field(default_factory=dict)
    size_nouns_list: list[SizeNoun] = field(default_factory=list)
    overlap_threshold: float | None = None
    relaxed_overlap_threshold: float | None = None
    shell_mm: float | None = None
    finding_singular: str = "lesion"
    finding_plural: str = "lesions"
    multiple_from: int = 3
    measurement_rounding_mm: float = 1.0
    separation_min_mm: float = 5.0
    groupings_list: list[Grouping] = field(default_factory=list)
    spread_min_regions: int = 3
    spread_min_overlap: float = 0.10
    spread_min_cover: float = 0.9
    relative_terms: dict[str, dict[str, float]] = field(default_factory=dict)

    emits_attested_variants: bool = False
    emits_size_nouns: bool = False
    emits_aggregates: bool = False
    emits_paired_sides: bool = False
    emits_organ_phrase: bool = True  # "lesions in the <organ>"; off where reports use the adjective form only
    emits_size_measurement: bool = False

    # -- wording ---------------------------------------------------------------------------------

    def region_phrase(self, region: str) -> str:
        return self.region_phrases(region)[0]

    def region_phrases(self, region: str) -> list[str]:
        return region_phrases_in(self.region_to_phrases, region)

    def _further_wordings(self, regions: tuple[str, ...]) -> list[list[str]]:
        """The wordings past the first, one phrase list per wording.

        A rank is emitted only when *every* region of the group has a wording at it. Mixing
        "right upper lobe" with "lower lobe of the right lung" in one phrase is a form nobody
        writes, and `join_regions` factorises a shared head such a mix would not have.
        """
        per_region_list = [self.region_phrases(region) for region in regions]
        depth = min(len(phrases_list) for phrases_list in per_region_list)
        return [[phrases_list[rank] for phrases_list in per_region_list] for rank in range(1, depth)]

    def join_regions(self, regions: tuple[str, ...], phrases_list: list[str]) -> str:  # noqa: ARG002
        return " and ".join(f"the {phrase}" for phrase in phrases_list)

    def finding_nouns(self, sizes_mm: list[float | None], n_instances: int) -> list[str]:
        """The nouns this group may be called: the generic one, plus a size-derived one if it fits.

        A group whose lesions straddle two size bands has no single right noun, so it keeps the
        generic term rather than claiming one; so does a group whose sizes are unknown.
        """
        plural = n_instances > 1
        nouns_list = [self.finding_plural if plural else self.finding_singular]
        if not self.emits_size_nouns or not self.size_nouns_list:
            return nouns_list
        known_list = [size for size in sizes_mm if size]
        if len(known_list) != len(sizes_mm) or not known_list:
            return nouns_list
        for band in self.size_nouns_list:
            if all(band.covers(size) for size in known_list):
                nouns_list.append(band.plural if plural else band.noun)
                break
        return nouns_list

    def finding_label(self, noun: str, canonical: str) -> str:
        """The finding and where it is: "lesion in the right upper lobe". The one place that says it."""
        return f"{noun} in {canonical}"

    def prompt_variants(
        self, regions: tuple[str, ...], sizes_mm: list[float | None], merged_phrase: str | None = None
    ) -> list[PromptVariant]:
        """Every wording emitted for one region group; each becomes a label of its own.

        Every attested wording is `basic`, the first no differently from the rest: they are plain
        forms of the same region set, and separating them would let a consumer believe they differ
        in kind. Which one leads is a frequency fact about the corpus, not a fact about the label.
        """
        n_instances = len(sizes_mm)
        canonical = self._canonical_phrase(regions, merged_phrase)
        variants_list: list[PromptVariant] = []
        for noun in self.finding_nouns(sizes_mm, n_instances):
            variants_list.append(PromptVariant(self.finding_label(noun, canonical), "basic", noun))
            if self.emits_attested_variants and not merged_phrase:
                for phrases_list in self._further_wordings(regions):
                    label = f"{noun} in " + self.join_regions(regions, phrases_list)
                    variants_list.append(PromptVariant(label, "basic", noun))
            if self.emits_size_measurement and n_instances == 1 and sizes_mm[0]:
                label = f"{self.finding_label(noun, canonical)} measuring {self.measurement_text(sizes_mm[0])}"
                variants_list.append(PromptVariant(label, "measured", noun))
            if not regions and self.organ_adjective:
                # A group named from its annotation is the whole organ: its adjective form says so.
                variants_list.append(PromptVariant(f"{self.organ_adjective} {noun}", "noun_final", noun))
            if self.emits_aggregates and n_instances >= self.multiple_from:
                # `noun`, not the generic plural: the size band is exactly what "multiple nodules"
                # says over "multiple lesions", and `finding_nouns` already returns it pluralised.
                variants_list.append(PromptVariant(f"multiple {noun} in {canonical}", "multiple", noun))
        return _first_per_label(variants_list)

    def separating_variants(
        self, regions: tuple[str, ...], sizes_mm: list[float | None], merged_phrase: str | None = None
    ) -> list[tuple[int, PromptVariant]]:
        """`measuring` prompts that single one lesion out of a group, as ``(index in group, variant)``.

        A lesion qualifies when its size differs from **every** other lesion's by at least
        ``separation_min_mm``, and its rounded value too, so no two masks share a text.
        """
        if not self.emits_size_measurement or not all(sizes_mm):
            return []
        known_list = [float(size) for size in sizes_mm if size is not None]
        canonical = self._canonical_phrase(regions, merged_phrase)
        separating_list: list[tuple[int, PromptVariant]] = []
        for index, size in enumerate(known_list):
            if not all(self._separable(size, other) for j, other in enumerate(known_list) if j != index):
                continue
            for noun in self.finding_nouns([size], 1):
                label = f"{self.finding_label(noun, canonical)} measuring {self.measurement_text(size)}"
                separating_list.append((index, PromptVariant(label, "measured", noun)))
        return separating_list

    def measurement_text(self, size_mm: float) -> str:
        """The size rounded half up to ``measurement_rounding_mm``: 82.5 reads "83 mm", not Python's even "82 mm"."""
        value = math.floor(size_mm / self.measurement_rounding_mm + 0.5 + 1e-9) * self.measurement_rounding_mm
        return f"{value:g} mm"

    def _separable(self, size_a: float, size_b: float) -> bool:
        if self.measurement_text(size_a) == self.measurement_text(size_b):
            return False
        return abs(size_a - size_b) >= self.separation_min_mm

    # -- relative wordings ------------------------------------------------------------------------

    @property
    def emits_relative(self) -> bool:
        return bool(self.relative_terms)

    # The profile's relative terms, in the order their words are written; none by default.
    RELATIVE_TERMS: ClassVar[tuple[RelativeTerm, ...]] = ()
    # Word pairs a singling-out prompt never writes together: true of the geometry, read as a contradiction.
    CONFLICTING_WORDS: ClassVar[tuple[frozenset[str], ...]] = ()

    @classmethod
    def relative_threshold_paths(cls) -> set[str]:
        """The ``"<section>.<key>"`` thresholds its terms read from `relative_terms`."""
        values = [
            value
            for term in cls.RELATIVE_TERMS
            for value in (term.cut, term.band, *(term.within or ())[1:], *(term.doubtful_beyond or ())[1:])
        ]
        return {value for value in values if isinstance(value, str)}

    def relative_words(self, geometry: dict[str, Any], regions: tuple[str, ...]) -> dict[str, str | None]:
        """Per term, the lesion's word; ``""`` when it clearly has none, ``None`` when undecided (in the band).

        A term that ``requires`` another keeps its own ``""``: a lesion clearly away from the surface is
        clearly not subpleural, whatever its depth. Only its word is withheld while the required one is
        absent or undecided.
        """
        words = {term.name: term.word(geometry, regions, self.relative_terms) for term in self.RELATIVE_TERMS}
        return {
            term.name: (
                words[term.name] if term.requires is None or words[term.requires] or words[term.name] == "" else None
            )
            for term in self.RELATIVE_TERMS
        }

    def relative_label(self, noun: str, words: dict[str, str], canonical: str, size_mm: float | None) -> str:
        """The text of a relative prompt: its depth word, its place, and its measurement if given."""
        depth_terms = {term.name for term in self.RELATIVE_TERMS if term.depth}
        depth = [words[term] for term in words if term in depth_terms]
        orientation = [words[term] for term in words if term not in depth_terms]
        place = f"the {' '.join(orientation)} part of {canonical}" if orientation else canonical
        label = f"{' '.join([*depth, noun])} in {place}"
        return f"{label} measuring {self.measurement_text(size_mm)}" if size_mm is not None else label

    def relative_variants(
        self,
        regions: tuple[str, ...],
        geometries_list: list[dict[str, Any] | None],
        sizes_mm: list[float | None],
        merged_phrase: str | None = None,
    ) -> list[tuple[int, PromptVariant]]:
        """Prompts singling one lesion out of its group by where it sits, as ``(index, variant)``.

        For each lesion, the smallest set of terms (size first, then the profile's, in order) such
        that every other lesion of the group differs from it on at least one of them. A lesion its
        size alone sets apart already has its `measuring` prompt; the size is written only when it
        is part of the set. A set holds one depth word at most: a lesion only two of them tell apart
        ("peripheral subpleural") gets no prompt. Nor does a set write a pair of `CONFLICTING_WORDS`
        ("peripheral … medial part", "central … lateral part"): the next set that tells the lesion apart
        is taken instead.
        """
        if not self.emits_relative or len(sizes_mm) < 2 or not all(sizes_mm) or not all(geometries_list):
            return []
        words_list = [self.relative_words(geometry, regions) for geometry in geometries_list]
        terms = list(words_list[0])
        order = ["size", *terms]

        def tells_apart(term: str, i: int, j: int) -> bool:
            if term == "size":
                return self._separable(sizes_mm[i], sizes_mm[j])
            mine, theirs = words_list[i][term], words_list[j][term]
            return bool(mine) and theirs is not None and mine != theirs

        # Smallest first, and in `order` within a size: the first that fits is the one emitted.
        depth_terms = {term.name for term in self.RELATIVE_TERMS if term.depth}
        candidates_list = [
            set(subset)
            for k in range(1, len(order) + 1)
            for subset in combinations(order, k)
            if len(depth_terms.intersection(subset)) <= 1
        ]
        canonical = self._canonical_phrase(regions, merged_phrase)
        variants_list: list[tuple[int, PromptVariant]] = []
        for i in range(len(sizes_mm)):
            # Per other lesion, the terms on which lesion i differs from it.
            differing_list = [
                {term for term in order if tells_apart(term, i, j)} for j in range(len(sizes_mm)) if j != i
            ]
            chosen = next(
                (
                    candidate
                    for candidate in candidates_list
                    if all(candidate & other for other in differing_list)
                    and not self._conflicting(candidate, words_list[i])
                ),
                None,
            )
            if chosen is None or chosen == {"size"}:
                continue
            words = {term: words_list[i][term] for term in terms if term in chosen}
            size = sizes_mm[i] if "size" in chosen else None
            for noun in self.finding_nouns([sizes_mm[i]], 1):
                label = self.relative_label(noun, words, canonical, size)
                variants_list.append((i, PromptVariant(label, "relative", noun)))
        return variants_list

    def located_variants(
        self,
        regions: tuple[str, ...],
        geometries_list: list[dict[str, Any] | None],
        sizes_mm: list[float | None],
        merged_phrase: str | None = None,
    ) -> list[tuple[list[int], PromptVariant]]:
        """Finer localisations of a group, as ``(indices of the lesions named, variant)``.

        Per term and word, one prompt over the lesions of the group that have that word: "subpleural
        nodules in the right upper lobe" may name one lesion, some, or the whole group. A term is
        skipped for the group when any of its lesions is undecided on it (in the band): the mask could
        not say whether that lesion belongs. No measurement.
        """
        if not self.emits_relative or not geometries_list or not all(geometries_list):
            return []
        words_list = [self.relative_words(geometry, regions) for geometry in geometries_list]
        canonical = self._canonical_phrase(regions, merged_phrase)
        variants_list: list[tuple[list[int], PromptVariant]] = []
        for term in words_list[0]:
            values_list = [words[term] for words in words_list]
            if any(value is None for value in values_list):
                continue
            for word in dict.fromkeys(value for value in values_list if value):
                members_list = [i for i, value in enumerate(values_list) if value == word]
                for noun in self.finding_nouns([sizes_mm[i] for i in members_list], len(members_list)):
                    label = self.relative_label(noun, {term: word}, canonical, None)
                    variants_list.append((members_list, PromptVariant(label, "relative", noun)))
        return variants_list

    def spread_grouping(self, region_to_overlap: dict[str, float]) -> Grouping | None:
        """The grouping that names a lesion spread over many regions, or ``None``.

        A lesion is spread when at least ``spread_min_regions`` regions each hold ``spread_min_overlap``
        of it: the cascade, which names at most two regions, would leave part of it out. It is named
        instead by the smallest declared grouping holding ``spread_min_cover`` of it (a lobe, else the
        liver). Without a fitting grouping, the cascade's regions stand.
        """
        if sum(overlap >= self.spread_min_overlap for overlap in region_to_overlap.values()) < self.spread_min_regions:
            return None
        total = sum(region_to_overlap.values())
        for grouping in sorted(self.groupings_list, key=lambda grouping: len(grouping.regions_list)):
            held = sum(region_to_overlap.get(region, 0.0) for region in grouping.regions_list)
            if held >= self.spread_min_cover * total:
                return grouping
        return None

    def _conflicting(self, terms: set[str], words: dict[str, str | None]) -> bool:
        """Whether the words these terms give a lesion include a pair of `CONFLICTING_WORDS`."""
        written = {words[term] for term in terms if term in words}
        return any(pair <= written for pair in self.CONFLICTING_WORDS)

    def _canonical_phrase(self, regions: tuple[str, ...], merged_phrase: str | None) -> str:
        if merged_phrase:
            return f"the {merged_phrase}"
        return self.join_regions(regions, [self.region_phrase(region) for region in regions])

    def _declared_aggregates(
        self, regions_to_sizes: dict[tuple[str, ...], list[float | None]], extra_sizes: list[float | None]
    ) -> list[AggregatePrompt]:
        """One aggregate per config grouping that covers at least one group of this sample.

        Same coverage rule as the built-in forms: a group counts when all its regions are among the
        grouping's, so a lesion straddling segments 6 and 7 belongs to the right posterior section
        and one straddling 5 and 6 belongs to neither section -- but to the right lobe.
        """
        prompts_list: list[AggregatePrompt] = []
        for grouping in self.groupings_list:
            covered = set(grouping.regions_list)
            sizes_list = [
                size for regions, sizes in regions_to_sizes.items() if set(regions) <= covered for size in sizes
            ]
            if grouping.scope == "organ":
                sizes_list = sizes_list + extra_sizes
            if not sizes_list:
                continue
            prompts_list.extend(
                AggregatePrompt(f"{noun} in the {phrase}", list(grouping.regions_list), grouping.scope, "basic", noun)
                for phrase in grouping.phrases_list
                for noun in self.finding_nouns(sizes_list, len(sizes_list))
            )
        return prompts_list

    def aggregate_prompts(  # noqa: C901
        self,
        regions_to_sizes: dict[tuple[str, ...], list[float | None]],
        extra_sizes: list[float | None] | None = None,
    ) -> list[AggregatePrompt]:
        """The coarser prompts over this sample's groups, one `AggregatePrompt` each.

        In order: the config `groupings`; "lesions in the <organ>"; the adjective form ("hepatic
        lesions"); each side ("the right lung"); both sides ("both lungs"); a paired region ("both
        upper lobes"). A group belongs to an aggregate when **all** its regions are among the
        aggregate's: a mass on the right middle/lower fissure is in "the right lung", one spanning
        both upper lobes in neither side's. A "both" form needs lesions it covers on each side.

        ``extra_sizes`` are lesions of the organ no region claimed: they count in the organ-wide forms
        only, never in a `sided` one (their side is unknown).
        """
        extra_sizes = list(extra_sizes or [])
        if not regions_to_sizes and not extra_sizes:
            return []
        prompts_list = self._declared_aggregates(regions_to_sizes, extra_sizes)
        if not self.organ_adjective and (not self.emits_aggregates or not self.organ):
            return prompts_list
        # Insertion-ordered rather than a set: the region order decides the emitted label order.
        regions_present: dict[str, None] = {}
        for regions in regions_to_sizes:
            for region in regions:
                regions_present[region] = None
        # Laterality is checked after the organ-level forms, not before: Couinaud segments carry
        # none, and "in the liver" is valid regardless.
        side_to_regions: dict[str, list[str]] = {}
        for region in regions_present:
            side = _side_of(region)
            if side:
                side_to_regions.setdefault(side, []).append(region)

        all_regions_list = list(regions_present)

        def groups_within(regions_list: list[str]) -> list[tuple[str, ...]]:
            return [regions for regions in regions_to_sizes if set(regions) <= set(regions_list)]

        def sizes_within(regions_list: list[str]) -> list[float | None]:
            return [size for regions in groups_within(regions_list) for size in regions_to_sizes[regions]]

        def add(
            phrase: str, regions_list: list[str], scope: str, wording: str, sided: bool = False, side: str | None = None
        ) -> None:
            """``scope`` is declared, not derived from what this sample happens to carry.

            Deriving it made "both upper lobes" an `organ` prompt on a sample whose lesions were all
            in the upper lobes -- true of that mask, but the phrase still names a part, and the eval
            slices by what the prompt asks for. The liver's `groupings` declare theirs the same way.
            """
            sided = sided or wording == "bilateral"
            sizes_list = sizes_within(regions_list) + ([] if sided else extra_sizes)
            if not sizes_list:
                return  # every group touching these regions also reaches outside them
            sides = {_side_of(region) for regions in groups_within(regions_list) for region in regions}
            if wording == "bilateral" and len(sides - {None}) < 2:
                return  # the lesions it would cover all lie on one side
            for noun in self.finding_nouns(sizes_list, len(sizes_list)):
                prompts_list.append(
                    AggregatePrompt(f"{noun} in {phrase}", regions_list, scope, wording, noun, sided, side)
                )

        # The organ alone, no laterality: 171 of the corpus's lung findings name the organ that way,
        # and it is the one coarse form the side and "both" prompts do not already cover.
        if self.emits_aggregates and self.organ and self.emits_organ_phrase:
            add(f"the {self.organ}", all_regions_list, "organ", "basic")
        if self.organ_adjective:
            sizes_list = sizes_within(all_regions_list) + extra_sizes
            for noun in self.finding_nouns(sizes_list, len(sizes_list)) if sizes_list else []:
                label = f"{self.organ_adjective} {noun}"
                prompts_list.append(AggregatePrompt(label, all_regions_list, "organ", "noun_final", noun))
        if not self.emits_aggregates or not self.organ:
            return prompts_list
        for side, regions_list in side_to_regions.items():
            # A kidney is one TotalSegmentator class per side: its side form would repeat the region's.
            if len(regions_list) == 1 and self.region_phrase(regions_list[0]) == f"{side} {self.organ}":
                continue
            add(f"the {side} {self.organ}", regions_list, "part", "basic", sided=True, side=side)
        if len(side_to_regions) == 2:
            add(f"both {self.organ}s", all_regions_list, "organ", "bilateral")
            if self.emits_paired_sides:
                for kind, regions_list in _by_kind(regions_present, self.organ).items():
                    if len({_side_of(region) for region in regions_list}) == 2:
                        add(f"both {_pluralise_head(kind.split())}", regions_list, "part", "bilateral")
        return prompts_list

    # -- tolerances ------------------------------------------------------------------------------

    def threshold(self, name: str, fallback: float | None) -> float | None:
        """A profile default, or the shared config value when the profile states none."""
        value = getattr(self, name, None)
        return fallback if value is None else value


def _first_per_label(variants_list: list[PromptVariant]) -> list[PromptVariant]:
    """Keep the first variant of each label, in order.

    Two nouns can produce the same string (`multiple lesions in …`), and the first is the one whose
    axes describe it.
    """
    seen: dict[str, PromptVariant] = {}
    for variant in variants_list:
        seen.setdefault(variant.label, variant)
    return list(seen.values())


SIDE_WORDS = frozenset({"left", "right"})


def _words_in(name: str) -> list[str]:
    """A region or organ name as its words, whatever separates them."""
    return name.lower().replace("-", " ").replace("_", " ").split()


def _side_of(region: str) -> str | None:
    """The side a region name carries, wherever the name puts it.

    Read as a word rather than a suffix: TotalSegmentator suffixes it on the lobes and kidneys but
    infixes it elsewhere (`rib_left_5`). A further descriptor -- upper and lower, anterior and
    posterior -- is another word set here, not another parser.
    """
    return next((word for word in _words_in(region) if word in SIDE_WORDS), None)


def _banded(value: float | None, cut: float, band: float, low: str | None, high: str | None) -> str | None:
    """The word for the side of ``cut`` a value falls on: ``""`` for a side without one, ``None``
    within ``band`` of the cut or when the value is unknown."""
    if value is None or abs(value - cut) < band:
        return None
    return (low if value < cut else high) or ""


def _lobe_words(regions: tuple[str, ...]) -> list[str]:
    return _words_in(regions[0]) if len(regions) == 1 else []


def _caudal_word(regions: tuple[str, ...]) -> str:
    return "basal" if "lower" in _lobe_words(regions) else "lower"


def _cranial_word(regions: tuple[str, ...]) -> str:
    return "apical" if "upper" in _lobe_words(regions) else "upper"


def _medial_q(geometry: dict[str, Any], regions: tuple[str, ...]) -> float | None:
    """The centroid's quantile towards the midline in its lobe: towards the left for a right lobe, and back."""
    side = _side_of(regions[0]) if len(regions) == 1 else None
    if geometry["q_right"] is None or side is None:
        return None
    return 1 - geometry["q_right"] if side == "right" else geometry["q_right"]


def _by_kind(regions: dict[str, Any], organ: str) -> dict[str, list[str]]:
    """Group regions by what they are once the organ and the side are taken out of the name.

    The counterpart of `_side_of`, and it has to read names the same way: the two upper lobes are
    one kind whether the side is suffixed or infixed. A region left with nothing -- `kidney_left`
    is its organ and a side and no more -- is not a kind and is dropped: pairing it would claim
    "both" of a structure that has no parts, and the organ-level `both kidneys` already says it.
    """
    organ_words = set(_words_in(organ))
    kind_to_regions: dict[str, list[str]] = {}
    for region in regions:
        kind = " ".join(word for word in _words_in(region) if word not in SIDE_WORDS and word not in organ_words)
        if kind:
            kind_to_regions.setdefault(kind, []).append(region)
    return kind_to_regions


def _common_head(phrases_list: list[str], from_end: bool) -> tuple[list[str], list[list[str]]]:
    """Split each phrase into the words all of them share at one end, and what is left."""
    words_lists = [phrase.split() for phrase in phrases_list]
    shared: list[str] = []
    while all(words_lists):
        index = -1 if from_end else 0
        candidate = words_lists[0][index]
        if not all(words[index] == candidate for words in words_lists):
            break
        shared.append(candidate)
        words_lists = [words[:-1] if from_end else words[1:] for words in words_lists]
    if from_end:
        shared.reverse()
    return shared, words_lists


PREPOSITIONS = frozenset({"of", "in", "at", "on"})


def _pluralise_head(words_list: list[str]) -> str:
    """Pluralise the head noun of a phrase: the last word before a preposition, else the last word.

    "upper lobe" -> "upper lobes", but "lobe of the right lung" -> "lobes of the right lung". The
    head is not at a fixed position, which is why the position is derived rather than assumed.
    """
    head_index = len(words_list) - 1
    for index, word in enumerate(words_list):
        if word in PREPOSITIONS and index:
            head_index = index - 1
            break
    return " ".join(words_list[:head_index] + [_pluralise(words_list[head_index])] + words_list[head_index + 1 :])


def _pluralise(word: str) -> str:
    if word.endswith("y") and not word.endswith(("ay", "ey", "oy", "uy")):
        return f"{word[:-1]}ies"
    if word.endswith(("s", "x", "ch", "sh")):
        return f"{word}es"
    return f"{word}s"


@dataclass
class LungProfile(AnatomyProfile):
    """Pulmonary lobes, named as reports name them.

    Over the 4321 RexGrounding-CT findings that name a lobe, "right upper lobe" appears 2200 times,
    "upper lobe of the right lung" 827, and TotalSegmentator's "lung upper lobe right" never.

    The noun-final form is "pulmonary nodule" (172 occurrences), not "left lung nodule", which the
    corpus uses once in 7180 findings -- laterality goes in a prepositional phrase.
    """

    name: str = "lung"
    organ: str | None = "lung"
    organ_adjective: str | None = "pulmonary"
    relaxed_overlap_threshold: float | None = 0.1
    emits_attested_variants: bool = True
    emits_size_nouns: bool = True
    emits_aggregates: bool = True
    emits_paired_sides: bool = True
    emits_size_measurement: bool = True

    # Depth, then position in the lobe; surface words only in the outer third, "peripheral" not by the mediastinum.
    RELATIVE_TERMS: ClassVar[tuple[RelativeTerm, ...]] = (
        RelativeTerm(
            "peripheral",
            "depth_rel",
            1 / 3,
            "depth.band",
            below="peripheral",
            depth=True,
            within=(_medial_q, "peripheral.max_medial_q", "peripheral.medial_band"),
        ),
        RelativeTerm(
            "central",
            "depth_rel",
            2 / 3,
            "depth.band",
            above="central",
            depth=True,
            doubtful_beyond=(_medial_q, "peripheral.max_medial_q", "peripheral.medial_band"),
        ),
        RelativeTerm(
            "subpleural",
            "surface_mm",
            "subpleural.max_mm",
            "subpleural.band_mm",
            below="subpleural",
            depth=True,
            requires="peripheral",
        ),
        RelativeTerm("craniocaudal", "q_superior", 0.5, "position.band", below=_caudal_word, above=_cranial_word),
        RelativeTerm("anteroposterior", "q_anterior", 0.5, "position.band", below="posterior", above="anterior"),
        RelativeTerm("mediolateral", _medial_q, 0.5, "position.band", below="lateral", above="medial"),
    )
    CONFLICTING_WORDS: ClassVar[tuple[frozenset[str], ...]] = (
        frozenset({"peripheral", "medial"}),
        frozenset({"subpleural", "medial"}),
        frozenset({"central", "lateral"}),
    )

    def join_regions(self, regions: tuple[str, ...], phrases_list: list[str]) -> str:
        """ "right upper lobe" + "right lower lobe" -> "the right upper and lower lobes"."""
        if len(phrases_list) < 2:
            return super().join_regions(regions, phrases_list)
        tail, remainder = _common_head(phrases_list, from_end=True)
        head, middles = _common_head([" ".join(words) for words in remainder], from_end=False)
        if not tail or not any(middles):
            return super().join_regions(regions, phrases_list)
        qualifiers = " and ".join(" ".join(words) for words in middles)
        prefix = " ".join(head + [qualifiers]) if head else qualifiers
        return f"the {prefix} {_pluralise_head(tail)}"


DOME_SEGMENTS = frozenset({"liver_segment_7", "liver_segment_8"})


@dataclass
class LiverProfile(AnatomyProfile):
    """Couinaud segments, written as a list rather than repeated."""

    name: str = "liver"
    organ: str | None = "liver"
    organ_adjective: str | None = "hepatic"
    emits_size_measurement: bool = True

    # Depth in the liver, the dome, then position against the middle of the segment, in mm.
    RELATIVE_TERMS: ClassVar[tuple[RelativeTerm, ...]] = (
        RelativeTerm(
            "subcapsular",
            "surface_mm",
            "subcapsular.max_mm",
            "subcapsular.band_mm",
            below="subcapsular",
            depth=True,
            requires="peripheral",
        ),
        RelativeTerm("peripheral", "depth_rel", 1 / 3, "depth.band", below="peripheral", depth=True),
        RelativeTerm("central", "depth_rel", 2 / 3, "depth.band", above="central", depth=True),
        RelativeTerm("dome", "below_top_mm", "dome.max_mm", "dome.band_mm", below="dome", only_in=DOME_SEGMENTS),
        RelativeTerm("craniocaudal", "offset_superior_mm", 0.0, "position.margin_mm", below="lower", above="upper"),
        RelativeTerm(
            "anteroposterior", "offset_anterior_mm", 0.0, "position.margin_mm", below="posterior", above="anterior"
        ),
    )

    def relative_label(self, noun: str, words: dict[str, str], canonical: str, size_mm: float | None) -> str:
        """ "subcapsular lesion in the upper part of the liver segment VI", "… in the liver segment IVa",
        "lesion at the hepatic dome in the liver segment VIII"."""
        words = dict(words)
        if canonical.endswith("segment IV") and words.get("craniocaudal"):
            canonical += "a" if words.pop("craniocaudal") == "upper" else "b"
        dome = words.pop("dome", None)
        label = super().relative_label(noun, words, canonical, size_mm)
        return label.replace(f"{noun} in ", f"{noun} at the hepatic dome in ", 1) if dome else label

    def join_regions(self, regions: tuple[str, ...], phrases_list: list[str]) -> str:
        """ "liver segment V" + "liver segment VIII" -> "the liver segments V and VIII"."""
        if len(phrases_list) < 2:
            return super().join_regions(regions, phrases_list)
        head, remainder = _common_head(phrases_list, from_end=False)
        if not head or not all(remainder):
            return super().join_regions(regions, phrases_list)
        tails = " and ".join(" ".join(words) for words in remainder)
        return f"the {_pluralise_head(head)} {tails}"


@dataclass
class SolidOrganProfile(AnatomyProfile):
    """An abdominal organ TotalSegmentator segments whole: the region, the measurement, nothing finer.

    TotalSegmentator has no sub-part (pancreatic head, renal pole), so none is named.
    """

    emits_size_measurement: bool = True


@dataclass
class KidneyProfile(SolidOrganProfile):
    """ "renal lesions" and "lesions in both kidneys"."""

    name: str = "kidney"
    organ: str | None = "kidney"
    organ_adjective: str | None = "renal"
    emits_aggregates: bool = True
    emits_organ_phrase: bool = False


@dataclass
class PancreasProfile(SolidOrganProfile):
    """ "lesion in the pancreas", and "pancreatic lesion"."""

    name: str = "pancreas"
    organ_adjective: str | None = "pancreatic"


@dataclass
class ColonProfile(SolidOrganProfile):
    """ "lesion in the colon", and "colonic lesion"."""

    name: str = "colon"
    organ_adjective: str | None = "colonic"


PROFILE_CLASSES: dict[str, type[AnatomyProfile]] = {
    "generic": AnatomyProfile,
    "lung": LungProfile,
    "liver": LiverProfile,
    "kidney": KidneyProfile,
    "pancreas": PancreasProfile,
    "colon": ColonProfile,
}


def build_profile(name: str | None, **overrides: Any) -> AnatomyProfile:
    """Instantiate a profile by name, applying the config's overrides on top of its defaults."""
    profile_class = PROFILE_CLASSES.get(name or "generic")
    if profile_class is None:
        raise ValueError(f"Unknown profile {name!r}; known: {sorted(PROFILE_CLASSES)}")
    return profile_class(**{key: value for key, value in overrides.items() if value is not None})
