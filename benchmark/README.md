# LesionLoc-BodyCT

The scorer of the LesionLoc-BodyCT benchmark, on CT scans of LIDC-IDRI and AbdomenAtlas 3.0. It has two tasks, scored
apart:

- **Segmentation**: segment the lesions a location-grounded prompt designates ("nodules in the right upper lobe",
  "lesions in both kidneys").
- **VQA**: answer yes / no, multiple-choice and open questions about the lesions of a 3D CT scan.

The dataset, ground truth included, is released on Hugging Face
([raidium/LesionLoc-BodyCT](https://huggingface.co/datasets/raidium/LesionLoc-BodyCT)); the benchmark is its test
split. Run your model on it, write its predictions in the format below, and this package computes the benchmark's
metrics.

## Install

Python 3.11 or later.

```bash
pip install "git+https://github.com/raidium-med/LesionCompass#subdirectory=benchmark"
```

For development, from `benchmark/`: `uv sync`, then `uv run pre-commit install` (the repository's hooks: ruff, black
and isort).

## Data

Download the dataset into a directory:

```bash
hf download raidium/LesionLoc-BodyCT --repo-type dataset --local-dir data
```

It holds one directory per dataset (`LIDC-IDRI/`, `AbdomenAtlas-3.0/`), whose layout is described in
[DATA_FORMAT.md](DATA_FORMAT.md), and beside them the dataset card, its license and the anatomy masks the build used
(`anatomy/`), which the scorer does not read. The scorer checks every file it reads against the dataset's
`manifest.json`. `--include "LIDC-IDRI/*"` downloads one dataset only, and `--exclude "*/images/*"` everything but the
CTs.

**AbdomenAtlas 3.0 scans left out.** On 10 December 2026, AbdomenAtlas 3.0 stopped distributing the CTs it took from
RSNA 2023 Abdominal Trauma Detection. The release leaves out the 327 scans built from them (251 train, 43 val and 33
test scans), with their 1,687 prompts and 2,363 questions; every other file is the one the paper used. The paper's
AbdomenAtlas 3.0 results, which include these scans, are therefore not reproduced exactly, while LIDC-IDRI is unchanged.
The per-question-type prior and the short subsets are the paper's, computed before the scans were removed.

## Preprocessing

The images follow the method that built the benchmark, which works on the scans as they are: it computes lesion
instances and anatomical regions without resampling. So the only preprocessing is the orientation:

- each CT is the source dataset's volume (AbdomenAtlas 3.0, LIDC-IDRI) at its native voxel spacing, in Hounsfield
  units, never resampled, cropped or windowed;
- it is reoriented to the closest canonical RAS orientation (`nibabel.as_closest_canonical`): axes are only permuted
  and flipped, so no voxel value changes;
- the ground-truth masks are on the same grid.

A model may resample or crop the image as it needs, but must return each mask on the image's grid.

## Segmentation

**Input**: the CT `images/<scan_id>.nii.gz`, and the prompts of `seg/prompts.jsonl` (`prompt_id`, `scan_id`, `text`).
The images are at their native spacing, in the closest canonical RAS orientation.

**Submission**: a directory, or a zip of it, holding one binary mask per prompt:

```
<dataset>/<scan_id>/<prompt_id>.nii.gz
```

- A mask must be on the grid of its image: same shape, same affine. Any non-zero voxel is foreground.
- A mask may also be a `.nii`, and its suffix in any case. Other files are ignored, with a warning that lists them.
- A prompt without a mask is scored as an empty prediction.
- A mask of an unknown prompt is an error, to catch typos.

```bash
lesionloc-bodyct seg --data-dir <data dir> --pred <submission dir or zip> --out <output dir> [--workers 8]
```

**Metrics**, as in [the paper](https://arxiv.org/abs/2612.18862) (Sec. 5.1.2 and App. C.1.2; code in
`src/lesionloc_bodyct/seg/metrics.py`):

- **Dice**: the voxel Dice of the prediction and the prompt's mask. Large lesions dominate it.
- **F1**: the mask is split into its lesions, and the prediction into its connected components. A lesion is *found*
  when the prediction covers at least 20 % of it; a component is *correct* when at least 20 % of it lies on the mask.
  F1 is the harmonic mean of the share of lesions found and the share of components correct, 0 on an empty
  prediction. It counts lesions and components, so a missed small lesion weighs as much as a large one.
- **Grounding benefit**: a grounded prompt (single or multiple lesions) is also scored with the predictions of its
  organ's whole-organ prompts, against its own lesions. The mean of those scores is its whole-organ reference, and the
  benefit is the prompt's score minus that reference. A model that ignores the location gains nothing; one that reads
  it improves whenever the organ holds other lesions. A grounded prompt whose organ has no whole-organ prompt in the
  scan takes its own score as reference. The single-lesion prompts are also split by whether their scan holds one
  lesion or several (*Single-lesion volume*, *Multi-lesion volume*, as in Tab. 2).

**Aggregation** (`scores.py`): scores are averaged per prompt category (whole organ, single lesion, multiple lesions),
wording and organ, over units rather than prompts, so that a target named by many paraphrases weighs no more than one
named once. The whole-organ prompts of an organ in a scan form one unit; so does a target (the lesions a prompt
designates in a scan) under one wording, its paraphrases averaged. Organs are pooled, each weighted by its number of
units. *Grounded* averages, per organ, its categories and wordings, each counting once; *All prompts* is the mean of
*Whole organ* and *Grounded*, weighted by their units.

**By lesion size** (`sizes.py`): Dice and F1 are also given per size bin (< 8, 8–16, ≥ 16 mm, the diameter of the
sphere of the lesion's volume), each lesion scored in its own bin whichever prompt names it.

**Outputs**:

- `metrics.md` and `metrics.json`;
- `summary.csv` (All prompts, Whole organ, Grounded, Grounded (whole-organ pred.), Grounding benefit), `scores.csv`,
  `grounding.csv` and `scores_by_size.csv`, per dataset and pooled. Besides Dice and F1, `scores.csv` gives the
  recall and precision behind F1, the Dice of the lesions found and the false positives per prompt;
- `prompts.csv`, `lesions.csv` and `components.csv`, one row per prompt, per lesion and per predicted component.

## VQA

**Input**: the CT images and the questions of `vqa/questions.jsonl` (`id`, `scan_id`, `question`, `format`,
`options`). A multiple choice lists its options after the question. The paper asked each model the question followed
by one of these instructions:

| Format | Instruction |
|---|---|
| `closed` | `Answer with yes or no.` |
| `mcq` | `Answer with the letter of the correct option.` |
| `open` | `Answer the question using a single word or phrase.` |

**Submission**: a JSON lines file, or a zip of such files, with one line per question:

```json
{"id": "a1b2c3d4e5-01", "answer": "A"}
```

- The answer is the model's text. The scorer reads it strictly: `yes` or `no`; the letter of an option (or the one
  option the text names); for an open question, the one count, side, lung lobe, liver segment or kidney the text
  commits to. Reasoning is ignored: a `<think>…</think>` block, or all the text up to the last
  `</think>`.
- An answer that cannot be read, or is missing, counts as wrong. Its share is reported.
- An answer to an unknown question, or two answers to the same question, are errors.

```bash
lesionloc-bodyct vqa --data-dir <data dir> --pred <answers.jsonl or zip> --out <output dir>
```

**Metrics** (definitions in `src/lesionloc_bodyct/vqa/metrics.py`), per dataset and pooled:

- accuracy on the simple tier (an entry check: a large lesion alone in its scan), then on the main tier's closed,
  multiple-choice and open questions, with their micro (per question) and macro (per format) averages;
- 95 % intervals over 1,000 resamples of the scans;
- references: chance (closed and multiple choice) and the per-question-type prior (the training split's most frequent
  answer per question type), with the gain over the prior;
- the main tier's accuracy by question family, organ and lesion size.

**Outputs**: `metrics.md`, `metrics.json`, and `questions.csv`, one row per question.

## Splits and subsets

Both commands score one split: `--split test` (the default) for the benchmark, `--split val` to evaluate on the
validation split, when the data holds it. A submission then needs only the predictions of that split.

`--subset short` scores the split's short subset only: for segmentation, one prompt per scan, organ and category; for
VQA, one closed question and one multiple choice per scan and tier. It allows quicker runs. Results on a short subset
and on its full split are not comparable.

## License

The code is released under the Apache 2.0 license ([LICENSE](../LICENSE)). The data keep the licenses of their
sources:

- LIDC-IDRI's under CC BY 3.0: cite its data (doi:10.7937/K9/TCIA.2015.LO9QL9SX), its paper and The Cancer Imaging
  Archive;
- AbdomenAtlas 3.0's under CC BY-NC-SA 4.0, for non-commercial use, data derived from them under the same license:
  cite RadGPT.

The dataset card gives these references.

## Citation

If you use LesionCompass or LesionLoc-BodyCT, cite the paper,
[LesionCompass: Probing Location Understanding in Text-Prompted 3D Medical Models](https://arxiv.org/abs/2612.18862):

```bibtex
@misc{danielou2026lesioncompass,
  title         = {{LesionCompass}: Probing Location Understanding in Text-Prompted {3D} Medical Models},
  author        = {Danielou, Th{\'e}o and Saporta, Antoine and Manceron, Pierre and Dancette, Corentin},
  year          = {2026},
  eprint        = {2612.18862},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.18862}
}
```
