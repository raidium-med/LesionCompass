# Data format

This file is the contract between the data produced by the LesionCompass method and the scorer. Every split (train,
validation, test) follows it; the benchmark scores the test split. The scorer reads only what is listed here, and
refuses data that does not follow it.

## Layout

One directory per dataset, side by side under a data directory:

```
<data_dir>/
  LIDC-IDRI/
  AbdomenAtlas-3.0/
```

Each dataset directory holds the splits it ships (`train`, `val`, `test`), side by side in the same files:

```
manifest.json
images/<scan_id>.nii.gz                    # model input: the CT
seg/prompts.jsonl                          # model input and scoring fields: one segmentation prompt per line
seg/masks/<scan_id>/<prompt_id>.nii.gz     # ground truth: one binary mask per prompt
vqa/questions.jsonl                        # model input: one question per line
vqa/answers.jsonl                          # ground truth: one answer per question
lesions/attributes.jsonl                   # not scored: one lesion per line, its attributes
lesions/masks/<scan_id>.nii.gz             # not scored: every lesion of the scan, under its id
```

Every line of `seg/prompts.jsonl` and `vqa/questions.jsonl` names its split, and the lines of a scan all name the
same. The scorer scores one split at a time (`--split`, `test` by default).

The scorer reads `manifest.json` for both tasks, plus `seg/prompts.jsonl` and `seg/masks/` for segmentation, and
`vqa/questions.jsonl` and `vqa/answers.jsonl` for VQA. It reads neither the images nor `lesions/`.

## Grid

- **Images** are the CT volumes at their native voxel spacing, in Hounsfield units, reoriented to the closest canonical
  RAS orientation (`nibabel.as_closest_canonical`): axes are permuted and flipped, never resampled.
- **Masks** (`seg/masks/`) have exactly the shape and the affine of the image of their scan. Their voxels are 0 or 1
  (`uint8`); the lesion masks hold lesion ids ([Lesions](#lesions)).

Predicted masks must be on the same grid: same shape, same affine.

## `manifest.json`

```json
{
  "dataset": "LIDC-IDRI",
  "version": "1.0.0",
  "counts": {"test": {"scans": 82, "prompts": 2645, "prompts_short": 208, "questions": 785, "questions_short": 173}},
  "files": {"seg/prompts.jsonl": "<sha256>", "seg/masks/<scan_id>/<prompt_id>.nii.gz": "<sha256>", "...": "..."}
}
```

`files` gives the SHA-256 of every file of the dataset directory but the manifest. The scorer checks the files it reads
against it, and records `dataset` and `version` in its output.

## Segmentation

### `seg/prompts.jsonl`

| Field | Type | Meaning |
|---|---|---|
| `prompt_id` | str | Unique id, `<scan_id>-<NNN>` |
| `scan_id` | str | The scan the prompt is about |
| `text` | str | The prompt given to the model |
| `category` | str | `whole_organ`, `multiple_lesions` or `single_lesion` |
| `organ` | str | `lung`, `liver`, `kidney`, `pancreas`, `colon` |
| `wording` | str | How the prompt designates its lesions, among its category's wordings (below) |
| `lesion_ids` | list[int] | The lesions the mask covers, by scan-level id: an id names the same lesion in every prompt of its scan |
| `split` | str | The split of the prompt's scan: `train`, `val` or `test` |
| `short` | bool | Whether the prompt belongs to the short subset of its split (val and test only) |

The categories, the wordings and the short subset are those of the paper (Sec. 3.2 and 4, Tab. 9):

- Every prompt designates at least one lesion. Prompts overlap: a lesion is named by its region's prompts, its organ's,
  and their paraphrases.
- **Category.** A prompt naming the whole organ (by its noun, its adjective, or as both lungs or both kidneys), with no
  size, is `whole_organ` when it names every lesion of the organ, whatever their number. Any other prompt is
  `single_lesion` when it names one lesion, `multiple_lesions` when it names several. The category is decided over
  every prompt of the scan, whatever subset is scored.
- **Wordings** per category, with the examples of Tab. 9:
  - `whole_organ`: `Organ (name)` ("lesions in the lung"), `Organ (adjective)` ("pulmonary lesions"), `Bilateral`
    ("lesions in both lungs");
  - `single_lesion`: `Region` ("lesion in the right upper lobe"), `Region + Position (optional)` ("lesion in the
    lateral part of the right upper lobe": the lesion is the only one of its region), `Region + Position (required)`
    ("lesion in the anterior part of the right upper lobe": the position singles one lesion out of a region holding
    several), `Region + Size` ("lesion in the right upper lobe measuring 5 mm");
  - `multiple_lesions`: `Region` ("lesions in the right upper lobe"), `Region + Position` ("lesions in the lateral part
    of the right upper lobe"), `Bilateral` ("lesions in both upper lobes"), `Multiple (stated)` ("multiple lesions in
    the right upper lobe").
- **Short subset.** For each organ of a val or test scan, one prompt per category it has, selected deterministically
  without reading the prompt text.

### `seg/masks/<scan_id>/<prompt_id>.nii.gz`

The union of the masks of the prompt's lesions. To score lesion by lesion, the scorer splits it back into its
`len(lesion_ids)` lesions, from its connected components (26-connectivity). When there are more pieces than lesions
(an annotation cut into fragments), the largest pieces are the lesions and every other piece joins the nearest of
them, so the mask of a single lesion stays one lesion. When there are fewer (lesions that touch), the pieces are kept
as they are.

## VQA

### `vqa/questions.jsonl`

| Field | Type | Meaning |
|---|---|---|
| `id` | str | Unique id, `<scan_id>-<NN>` |
| `scan_id` | str | The scan the question is about |
| `tier` | str | `main`, or `simple` for the entry check (a large lesion alone in its scan) |
| `format` | str | `closed` (yes / no), `mcq` (one correct option among 2 to 4), `open` (a word or a number) |
| `question` | str | The question as asked; a multiple choice lists its options after it, one per line (`A. …`) |
| `options` | list[str] | The options of a multiple choice, in letter order; empty otherwise |
| `split` | str | The split of the question's scan: `train`, `val` or `test` |
| `short` | bool | Whether the question belongs to the short subset of its split (val and test only) |

**Short subset.** For each val or test scan and tier, one closed question and one multiple choice. Open questions are
never in it.

### `vqa/answers.jsonl`

| Field | Type | Meaning |
|---|---|---|
| `id` | str | The question's id |
| `answer` | str | The canonical answer (below) |
| `family` | str | What the question asks (below) |
| `organ` | str | `lung`, `liver`, `kidney`, `pancreas`, `colon`, or `mixed` for a size comparison between two organs; for `organ_choice`, the organ of the right option |
| `size_mm` | float or null | The size of the lesion the answer hinges on (below); null when it hinges on none |
| `prior_answer` | str or null | The answer of the per-question-type prior (below), in canonical form; null for a closed or open question whose type no training question has |

**Canonical answers**
- `closed`: `yes` or `no`.
- `mcq`: the letter of the correct option, `A` to `D`.
- `open`, by family:
  - `count`: a whole number written in figures (`"2"`);
  - `laterality`: `left`, `right` or `both`;
  - `location` and `largest`: a lung lobe (`right upper lobe`, `right middle lobe`, `right lower lobe`,
    `left upper lobe`, `left lower lobe`), a liver segment (`liver segment I` to `liver segment VIII`), or a kidney
    (`left kidney`, `right kidney`).

**Families**: `presence`, `relative_position`, `size_category`, `size_compare` (closed); `absence_choice`, `count`,
`largest`, `laterality`, `location`, `organ_choice`, `region_choice`, `size_compare` (multiple choice); `count`,
`largest`, `laterality`, `location` (open).

**Size.** The longest side, in millimeters, of the bounding box of the lesion the question hinges on. For `presence`,
`region_choice` and `organ_choice`, that is the largest lesion the answer rests on; for the other families, the
smallest. The scorer bins it into `<5`, `5-10`, `10-20` and `>=20 mm`.

**Per-question-type prior.** The training split's most frequent answer to questions of the same type. A type is the
tier, the format, the family, the organ (except for `organ_choice`, whose answer is the organ), and for open questions
whether the question is in the plural. A multiple choice takes the option whose text was most often the right one, the
first option on a tie, and so `A` when no training question has its type; another format takes the most frequent answer,
the first in alphabetical order on a tie. For AbdomenAtlas 3.0, the training split it was computed on also held the 251
scans the release leaves out (README, [Data](README.md#data)).

**Chance**: one half on closed questions, one over the number of options on multiple choices. Open questions have
none.

## Lesions

`lesions/` describes the lesions of every scan with a prompt; the scorer does not read it.

- `lesions/masks/<scan_id>.nii.gz`: on the image's grid, each voxel holds the id of its lesion, 0 elsewhere (`uint8`,
  or `uint16` past 255 lesions). The ids are those of `lesion_ids` in `seg/prompts.jsonl`.
- `lesions/attributes.jsonl`: one line per lesion of a scan with a prompt, with `lesion_id`, `scan_id` and `split`,
  then its organ, how it was placed, its regions, size and position; the fields are listed in the LesionCompass
  README (`lesioncompass/README.md`, "Lesion attributes").
