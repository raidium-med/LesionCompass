# The method, step by step

How LesionCompass turns a lesion segmentation dataset into prompts and questions (Sec. 3 and App. A of the paper), and
where each step lives. The settings are `src/lesioncompass/configs/lesioncompass.yaml` (prompts) and `configs/vqa.yaml`
(questions), with one overlay per dataset; the values given here are those LesionLoc-BodyCT was built with.

| Step | Module | Settings |
|---|---|---|
| 1. Lesion instances | `assignment.instance_components` | `connectivity`, `fragments`, `keep_source_instances` |
| 2. Anatomical context | `anatomy.py` | `tasks`, `label_rules`, `region_groups` |
| 3. Assigning instances to regions | `assignment.assign_instance`, `assign_by_shell` | `overlap_threshold` and the next keys, `spread_lesions` |
| 4. Measurements and positions | `assignment._instance_geometry`, `geometry.py`, `profiles.py` | `relative_terms` |
| 5. Prompts | `prompts.py`, `profiles.py` | `groupings`, `region_phrases`, `size_nouns`, `measured_separation` |
| 6. Questions | `vqa/scene.py`, `vqa/questions.py`, `vqa/generate.py` | `vqa.yaml` |
| 7. Categories, short subsets, release format | `short.py`, `build.py` | |

`lesioncompass build` runs every step. Steps 1 to 5 run once per output directory, scan by scan, and are kept for the
other commands: `lesioncompass prompts` then writes the prompt masks and does step 7 for the prompts,
`lesioncompass vqa` does step 6 and step 7 for the questions (a question is asked only of a scan with a prompt).

## 1. Lesion instances

A binary lesion mask is split into its connected components, 26-connectivity, no dilation. Pieces under 8 mm³ are
annotation specks: below 2 mm³, a piece joins the nearest lesion within 10 mm and is left out beyond; from 2 to 4 mm³ it
joins the nearest lesion within 10 mm and is a lesion of its own beyond; from 4 to 8 mm³, within 5 mm. A lesion's size
is measured without the specks joined to it. When the source already indexes its lesions (LIDC-IDRI's nodules), they
are kept as they are (`keep_source_instances`).

## 2. Anatomical context

TotalSegmentator segments the regions a scan's lesion classes need, and only those: a class naming its organ
(`lesion_lung`, `lesion_liver`, `lesion_kidney`, or a class an overlay maps to them) is placed among that organ's
regions only. The lungs give their five lobes (`total` task), the liver its eight Couinaud segments (`liver_segments`),
the kidneys their two sides (`total`). A class whose organ has no region (the pancreas and the colon in AbdomenAtlas)
is named after the organ the source gives (`label_localizations`) and needs no segmentation. Every region of a scan is
merged into one mask (`anatomy/<scan_id>.nii.gz`).

A structure is in the scan's field of view when its mask holds at least 1 cm³ (`min_visible_mm3` in `vqa.yaml`); for
AbdomenAtlas, the release's own organ masks prove it too (`source_structures`).

## 3. Assigning instances to regions

For a lesion I and a region R, o(I, R) is the share of I lying in R; regions holding less than 0.1 of it are no
candidates. The cascade:

1. the region with o ≥ 0.5; a second region of the same organ with o ≥ 0.35 is named too (`merged`; else `single`);
2. else the best pair of regions of one organ with o(I, R1) + o(I, R2) ≥ 0.5 (`merged`);
3. else the region with o ≥ 0.3, lowered to 0.1 in the lung (`relaxed`);
4. else the regions the lesion abuts: on its 5 mm shell, rules 1 and 2 again, when the candidate regions hold at least
   0.1 of the shell (`shell-single`, `shell-merged`);
5. else the lesion is dropped (`dropped`).

A lesion over at least three regions, each holding 10 % of it, is `spread`: it is named after the smallest grouping of
regions (a hepatic lobe or section, the liver) holding 90 % of its part inside the organ. Only the liver's regions are
grouped, so the rule only applies to the liver.

A dropped lesion within 10 mm of its organ counts in that organ's prompts: the organ-wide and side prompts it could
belong to are withheld, since their masks could not say whether it belongs. Farther, it is taken for an annotation
defect and ignored.

## 4. Measurements and positions

Each lesion's size is the longest side of its bounding box, in millimetres. In the lung and the liver, whose regions
are lobes and segments, its position within the organ is measured too (`geometry.py`). The organ is the union of its
regions and its lesions, holes filled, so that a lesion carved out of TotalSegmentator's mask makes no surface of its
own:

- `surface_mm`, the distance from the lesion to the organ's surface;
- `depth_rel`, the depth of its centre, 0 at the surface and 1 at the deepest point of its part of the organ;
- `below_top_mm`, from the top of the organ down to its centre;
- for a lesion in one region, its centre's quantile (`q_*`) and offset (`offset_*_mm`) along each patient axis.

These are then mapped to radiological terms (`relative_terms`, App. A.1, Tab. 8 of the paper): peripheral and
central (outer and inner third), subpleural and subcapsular (within 5 mm of the surface), the hepatic dome (segments VII
and VIII), segments IVa and IVb, and the halves of a region (apical or upper, lower or basal, anterior, posterior,
medial, lateral). Each threshold has a band around it within which no term is given; a value missing because the scan
cuts the organ gives none either.

## 5. Prompts

Lesions assigned to the same set of regions are grouped under one prompt, which may designate one lesion or several.
Then, per group and per organ:

- the region's own prompts; in the lung, in each attested wording ("right upper lobe", "upper lobe of the right
  lung"), with "nodule" (below 30 mm) or "mass" beside "lesion" when every lesion of the group falls in one size band;
  in the lung and the kidneys, "multiple lesions" from three lesions;
- a prompt stating the size ("measuring 12 mm") of a lesion alone in its region, or of a lesion whose size differs
  from every other of its group by at least 5 mm;
- in the lung and the liver, a lesion its position tells apart from the others of its group gets a prompt with the
  smallest set of terms, size first, that tells it apart (`relative_variants`), and a prompt per position term covers
  the lesions of the group having it;
- coarser prompts: the hepatic lobes and sections (`groupings`), a lung's side, both lungs or kidneys, both lobes of a
  kind ("lesions in both upper lobes"), the organ by its noun ("lesions in the lung", "lesion in the pancreas") and by
  its adjective ("hepatic lesions"). A lesion belongs to one of them when all its regions are among it.

A text two groups would share keeps the first. Each prompt's mask is the union of its lesions' masks.

## 6. Questions

Questions are drawn from the same lesions and from the structures in view (Sec. 3.3 of the paper). A lesion is
designated by a place it alone occupies, never by its size; no question states or asks a size in millimetres. An
absence, a count or a "the only lesion" is asserted only in an organ whose lesions are all annotated (`scope`), seen in
full (an organ the scan cuts keeps only "a lesion is there"), with no undecided lesion. A lesion is undecided for a
region or an organ when its overlap, its distance or its box leaves its membership open (`vqa/scene.py`).

The families: presence, size category, relative position and size comparison (yes / no); organ choice, region choice,
absence choice, count, laterality, location and largest (multiple choice, most also open). Per scan, at most 24
questions, with a cap per family. Across a split, yes and no are balanced per question kind, no answer of a categorical
family exceeds 40 % of its kind, and the correct letter of a multiple choice is spread evenly; wrong counts are drawn
between 1 and 5. The simple tier asks, of a scan holding a single large lesion in an organ seen in full, whether an
organ holds a lesion, which organ does, and on which side.

Every draw is seeded by the scan's id, and what the balance keeps follows a hash of the question: the same lesions give
the same questions.

## 7. Categories, short subsets and the release format

A prompt is `whole_organ` when it names the whole organ, with no size, and covers every lesion of the organ;
`single_lesion` or `multiple_lesions` otherwise, by its number of lesions. Its wording takes the paper's name (Tab. 9).
The short subsets keep, for each val and test scan, one prompt per organ and category, and one closed question and
one multiple choice per tier (Sec. 4 of the paper). Each answer carries the size of the lesion it hinges on and the
per-question-type prior: the training split's most frequent answer to questions of the same type.
