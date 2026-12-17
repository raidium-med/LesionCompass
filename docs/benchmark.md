# LesionCompass Benchmark

The LesionCompass Benchmark scores a model on a dataset that LesionCompass built, in the format of [DATA_FORMAT.md](DATA_FORMAT.md), with `lesioncompass benchmark`. It has two tasks, scored apart:

- **Segmentation**: segment the lesions a location-grounded prompt designates ("nodules in the right upper lobe", "lesions in both kidneys").
- **VQA**: answer yes / no, multiple-choice and open questions about the lesions of a 3D CT scan.

The benchmark scores a dataset's test split: run your model on it, write its predictions in the format below, and `lesioncompass benchmark` computes the metrics. The dataset can be:

- **LesionLoc-BodyCT**, the paper's dataset, on CT scans of LIDC-IDRI and AbdomenAtlas 3.0, to compare with the paper's models: its LIDC-IDRI part, ground truth included, is released on Hugging Face ([raidium/LesionLoc-BodyCT](https://huggingface.co/datasets/raidium/LesionLoc-BodyCT)), and its AbdomenAtlas 3.0 part is built by each user ([LesionLoc-BodyCT](#lesionloc-bodyct));
- **another dataset that LesionCompass built**, from a lesion segmentation dataset of your own ([Another dataset](#another-dataset)).

## Install

Python 3.11 or later.

```bash
pip install "git+https://github.com/raidium-med/LesionCompass"  # or, in a clone, a plain uv sync
```

The other subcommands of `lesioncompass` run the method that built the dataset, which needs `uv sync --all-extras` in a clone ([Install](lesioncompass.md#install) in `docs/lesioncompass.md`).

## Data

The scorer reads every dataset directory of a data directory (one holding a `manifest.json`, in the layout of [DATA_FORMAT.md](DATA_FORMAT.md)), checks every file it reads against that manifest, and gives the results of each dataset and pooled; `--datasets` keeps some of them only.

### LesionLoc-BodyCT

To compare with the paper's models, download the released part of LesionLoc-BodyCT into a directory:

```bash
hf download raidium/LesionLoc-BodyCT --repo-type dataset --local-dir data
```

`hf` is the Hugging Face CLI (`pip install -U huggingface_hub`). The download is 75 GB: `LIDC-IDRI/`, 67 GB of which are CTs, and beside it the dataset card, its license and the anatomy masks the build used (`anatomy/`), which the scorer does not read. `--exclude "*/images/*"` downloads everything but the CTs, enough to score. The LIDC-IDRI part is the paper's, file for file.

**AbdomenAtlas 3.0.** Its part is not released for now, for licensing reasons. Build it with LesionCompass from AbdomenAtlas 3.0's release ([Rebuild LesionLoc-BodyCT](lesioncompass.md#rebuild-lesionloc-bodyct) in `docs/lesioncompass.md`), into `data/AbdomenAtlas-3.0/`, and the scorer scores it beside LIDC-IDRI. Such a build differs from the paper's:

- since 10 December 2026, AbdomenAtlas 3.0 no longer distributes the CTs it took from RSNA 2023 Abdominal Trauma Detection, so a build lacks the 327 scans made from them (251 train, 43 val and 33 test scans);
- its questions, per-question-type prior and short subsets are drawn over the splits as they stand;
- its anatomy masks come from a new TotalSegmentator run, which may differ from the paper's by a few voxels.

The paper's AbdomenAtlas 3.0 results are therefore not reproduced exactly: [`lesionloc-bodyct.md`](lesionloc-bodyct.md) gives those of its models on such a build.

### Another dataset

LesionCompass turns a lesion segmentation dataset of your own into prompts and questions in the same format ([Apply it to another dataset](lesioncompass.md#apply-it-to-another-dataset) in `docs/lesioncompass.md`). Build it into the data directory (`lesioncompass build ... --out data` writes `data/<name>/`): the scorer scores it in the same way, beside LesionLoc-BodyCT or alone with `--datasets <name>`.

## Statistics

`lesioncompass benchmark stats --data-dir data` prints what a data directory holds, laid out as the tables of App. B.2 of the paper (Tab. 11 to 16): scans, lesions, prompts and questions per split, then lesions per organ, prompts per category and organ, and questions per family and organ. It reads the files as the scorer does, each checked against its manifest. [`lesionloc-bodyct.md`](lesionloc-bodyct.md) gives LesionLoc-BodyCT's counts, to check a download or a build against, and the results of the paper's models.

## Images

No preprocessing is needed. The images follow the method that built the dataset, which works on the scans as they are: it computes lesion instances and anatomical regions without resampling. Their only change from the source is the orientation:

- each CT is the source dataset's volume (for LesionLoc-BodyCT, AbdomenAtlas 3.0 or LIDC-IDRI) at its native voxel spacing, in Hounsfield units, never resampled, cropped or windowed;
- it is reoriented to the closest canonical RAS orientation (`nibabel.as_closest_canonical`): axes are only permuted and flipped, so no voxel value changes;
- the ground-truth masks are on the same grid.

A model may resample or crop the image as it needs, but must return each mask on the image's grid.

## Segmentation

**Input**: the CT `images/<scan_id>.nii.gz`, and the prompts of `seg/prompts.jsonl` (`prompt_id`, `scan_id`, `text`). The images are at their native spacing, in the closest canonical RAS orientation. The prompts file holds every split: run your model on the lines whose `split` is `test` (and whose `short` is true, for `--subset short`); masks for other splits are ignored.

**Submission**: a directory, or a zip of it, holding one binary mask per prompt:

```
<dataset>/<scan_id>/<prompt_id>.nii.gz
```

- `<dataset>` is the name of the dataset's directory, such as `LIDC-IDRI` or `AbdomenAtlas-3.0`.
- A mask must be on the grid of its image: same shape, same affine. Any non-zero voxel is foreground.
- A mask may also be a `.nii`, and its suffix in any case. Other files are ignored, with a warning that lists them.
- A prompt without a mask is scored as an empty prediction.
- A mask of an unknown prompt is an error, to catch typos.

```bash
lesioncompass benchmark seg --data-dir <data dir> --pred <submission dir or zip> --out <output dir> [--workers N]
```

`--workers N` scores N scans at once (1 by default).

For example, with `mask` a boolean array of the image's shape:

```python
from pathlib import Path

import nibabel as nib

image = nib.load("data/LIDC-IDRI/images/<scan_id>.nii.gz")
path = Path("pred/LIDC-IDRI/<scan_id>/<prompt_id>.nii.gz")
path.parent.mkdir(parents=True, exist_ok=True)
nib.save(nib.Nifti1Image(mask.astype("uint8"), image.affine), path)
```

To check the setup, score the ground truth: a submission whose `LIDC-IDRI/` links to `data/LIDC-IDRI/seg/masks/` scores 100.

**Metrics**, as in [the paper](https://arxiv.org/abs/2612.18862) (Sec. 5.1.2 and App. C.1.2; code in `src/lesioncompass/benchmark/seg/metrics.py`):

- **Dice**: the voxel Dice of the prediction and the prompt's mask. Large lesions dominate it.
- **F1**: the mask is split into its lesions, and the prediction into its connected components. A lesion is *found* when the prediction covers at least 20 % of it; a component is *correct* when at least 20 % of it lies on the mask. F1 is the harmonic mean of the share of lesions found and the share of components correct, 0 on an empty prediction. It counts lesions and components, so a missed small lesion weighs as much as a large one.
- **Grounding benefit**: a grounded prompt (single or multiple lesions) is also scored with the predictions of its organ's whole-organ prompts, against its own lesions. The mean of those scores is its whole-organ reference, reported as *Grounded (whole-organ pred.)*, and the benefit is the prompt's score minus that reference. A model that ignores the location gains nothing; one that reads it improves whenever the organ holds other lesions. A grounded prompt whose organ has no whole-organ prompt in the scan takes its own score as reference. The single-lesion prompts are also split by whether their scan holds one lesion or several (*Single-lesion volume*, *Multi-lesion volume*, as in Tab. 2).

**Aggregation** (`scores.py`): scores are averaged per prompt category (whole organ, single lesion, multiple lesions), wording and organ, over units rather than prompts, so that a target named by many paraphrases weighs no more than one named once. The whole-organ prompts of an organ in a scan form one unit; so does a target (the lesions a prompt designates in a scan) under one wording, its paraphrases averaged. Organs are pooled, each weighted by its number of units. *Grounded* averages, per organ, its grounded categories (single and multiple lesions) and their wordings, each counting once; *All prompts* is the mean of *Whole organ* and *Grounded*, weighted by their units.

**By lesion size** (`sizes.py`): Dice and F1 are also given per size bin (< 8, 8–16, ≥ 16 mm, the diameter of the sphere of the lesion's volume), each lesion scored in its own bin whichever prompt names it. The VQA bins sizes otherwise: by the longest side of the bounding box, the size its questions use (`size_mm` in [DATA_FORMAT.md](DATA_FORMAT.md)).

**Outputs**:

- `metrics.md` and `metrics.json`;
- `summary.csv` (All prompts, Whole organ, Grounded, Grounded (whole-organ pred.), Grounding benefit), `scores.csv`, `grounding.csv` and `scores_by_size.csv`, per dataset and pooled. Besides Dice and F1, `scores.csv` gives the recall and precision behind F1, the Dice of the lesions found and the false positives per prompt;
- `prompts.csv`, `lesions.csv` and `components.csv`, one row per prompt, per lesion and per predicted component.

## VQA

**Input**: the CT images and the questions of `vqa/questions.jsonl` (`id`, `scan_id`, `question`, `format`, `options`). A multiple choice lists its options after the question. As for segmentation, the file holds every split: answer the lines whose `split` is `test` (and whose `short` is true, for `--subset short`); answers for other splits are ignored. The paper asked each model the question followed by one of these instructions:

| Format | Instruction |
|---|---|
| `closed` | `Answer with yes or no.` |
| `mcq` | `Answer with the letter of the correct option.` |
| `open` | `Answer the question using a single word or phrase.` |

**Submission**: a JSON lines file, or a zip of such files, with one line per question:

```json
{"id": "a1b2c3d4e5-01", "answer": "A"}
```

- The answer is the model's text. The scorer reads it strictly: `yes` or `no`; the letter of an option (or the one option the text names); for an open question, the one count, side, lung lobe, liver segment or kidney the text commits to. Reasoning is ignored: a `<think>…</think>` block, or all the text up to the last `</think>`.
- An answer that cannot be read, or is missing, counts as wrong. Its share is reported.
- An answer to an unknown question, or two answers to the same question, are errors.

```bash
lesioncompass benchmark vqa --data-dir <data dir> --pred <answers.jsonl or zip> --out <output dir>
```

**Metrics** (definitions in `src/lesioncompass/benchmark/vqa/metrics.py`), per dataset and pooled:

- accuracy on the simple tier (an entry check: a large lesion alone in its scan), then on the main tier's closed, multiple-choice and open questions, with their micro (per question) and macro (per format) averages;
- 95 % intervals over 1,000 resamples of the scans;
- references: chance (closed and multiple choice) and the per-question-type prior (the training split's most frequent answer per question type), with the gain over the prior;
- the main tier's accuracy by question family, organ and lesion size;
- the entry check: whether the simple tier's 95 % interval lies above chance.

**Outputs**: `metrics.md`, `metrics.json`, and `questions.csv`, one row per question.

## Splits and subsets

Both tasks score one split: `--split test` (the default) for the benchmark, `--split val` to evaluate on the validation split, when the data holds it. A submission then needs only the predictions of that split.

`--subset short` scores the split's short subset only: for segmentation, one prompt per scan, organ and category; for VQA, one closed question and one multiple choice per scan and tier. It allows quicker runs. Results on a short subset and on its full split are not comparable.

## License

The code is released under the CC BY-NC 4.0 license, for non-commercial use ([LICENSE](../LICENSE)). LesionLoc-BodyCT's data derive from their sources:

- LIDC-IDRI's, released: its CTs under CC BY 3.0, the license of LIDC-IDRI, used under TCIA's [Data Usage Policy](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/), and the rest (prompts, questions, answers, masks and lesion attributes) under CC BY-NC 4.0: cite its data (doi:10.7937/K9/TCIA.2015.LO9QL9SX), its paper and The Cancer Imaging Archive;
- AbdomenAtlas 3.0's, once you build them, under CC BY-NC-SA 4.0, for non-commercial use, data derived from them under the same license: cite RadGPT.

The dataset card gives these references.

## Citation

If you use LesionCompass or LesionLoc-BodyCT, cite the paper, [LesionCompass: Probing Location Understanding in Text-Prompted 3D Medical Models](https://arxiv.org/abs/2612.18862):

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
