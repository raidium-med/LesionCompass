# LesionLoc-BodyCT

LesionLoc-BodyCT is the paper's dataset, which LesionCompass built from two public CT datasets: LIDC-IDRI (lung nodules) and AbdomenAtlas 3.0 (liver, kidney, pancreas and colon lesions). Its LIDC-IDRI part is released on Hugging Face ([raidium/LesionLoc-BodyCT](https://huggingface.co/datasets/raidium/LesionLoc-BodyCT)), the paper's file for file. Its AbdomenAtlas 3.0 part is built by each user from AbdomenAtlas 3.0's current release ([Rebuild LesionLoc-BodyCT](lesioncompass.md#rebuild-lesionloc-bodyct) in `docs/lesioncompass.md`), which no longer holds the 327 scans the paper took from RSNA 2023 Abdominal Trauma Detection.

This page gives the counts to check a download or a build against, and the results of the paper's models on the test split, to compare with.

## Counts

`lesioncompass benchmark stats --data-dir data --datasets LIDC-IDRI` (or `AbdomenAtlas-3.0`) prints these tables for one dataset ([Statistics](benchmark.md#statistics) in `docs/benchmark.md`).

### LIDC-IDRI

A download gives these counts exactly.

#### Size (Tab. 11)

| Count | train | val | test | total | short val | short test |
|---|---:|---:|---:|---:|---:|---:|
| CT scans | 686 | 82 | 82 | 850 | 82 | 82 |
| Lesions | 2,100 | 239 | 218 | 2,557 | 239 | 218 |
| Text prompts | 23,371 | 2,535 | 2,645 | 28,551 | 209 | 208 |
| VQA questions | 6,798 | 832 | 785 | 8,415 | 193 | 173 |

<details>
<summary>Lesions per organ, prompts per category and organ, questions per family and organ</summary>

#### Lesions per organ (Tab. 12)

| Lesions | train | val | test | total | short val | short test |
|---|---:|---:|---:|---:|---:|---:|
| Lung | 2,100 | 239 | 218 | 2,557 | 239 | 218 |
| Total | 2,100 | 239 | 218 | 2,557 | 239 | 218 |

#### Text prompts per category (Tab. 13)

| Prompts | train | val | test | total | short val | short test |
|---|---:|---:|---:|---:|---:|---:|
| **Whole organ** | 3,293 | 374 | 390 | 4,057 | 82 | 82 |
| Organ (name) | 1,328 | 161 | 159 | 1,648 | 29 | 28 |
| Organ (adjective) | 1,328 | 161 | 159 | 1,648 | 28 | 28 |
| Bilateral | 637 | 52 | 72 | 761 | 25 | 26 |
| **Single lesion** | 15,106 | 1,592 | 1,760 | 18,458 | 80 | 81 |
| Region | 4,872 | 524 | 600 | 5,996 | 21 | 21 |
| Region + Position (optional) | 6,060 | 616 | 726 | 7,402 | 20 | 20 |
| Region + Position (required) | 1,798 | 182 | 164 | 2,144 | 19 | 19 |
| Region + Size | 2,376 | 270 | 270 | 2,916 | 20 | 21 |
| **Multiple lesions** | 4,972 | 569 | 495 | 6,036 | 47 | 45 |
| Region | 2,633 | 295 | 252 | 3,180 | 12 | 12 |
| Region + Position | 1,471 | 186 | 159 | 1,816 | 12 | 12 |
| Bilateral | 547 | 51 | 55 | 653 | 12 | 12 |
| Multiple (stated) | 321 | 37 | 29 | 387 | 11 | 9 |
| Total | 23,371 | 2,535 | 2,645 | 28,551 | 209 | 208 |

#### Text prompts per category and organ, all splits (Tab. 14)

| Prompts | Lung | Total |
|---|---:|---:|
| **Whole organ** | 4,057 | 4,057 |
| Organ (name) | 1,648 | 1,648 |
| Organ (adjective) | 1,648 | 1,648 |
| Bilateral | 761 | 761 |
| **Single lesion** | 18,458 | 18,458 |
| Region | 5,996 | 5,996 |
| Region + Position (optional) | 7,402 | 7,402 |
| Region + Position (required) | 2,144 | 2,144 |
| Region + Size | 2,916 | 2,916 |
| **Multiple lesions** | 6,036 | 6,036 |
| Region | 3,180 | 3,180 |
| Region + Position | 1,816 | 1,816 |
| Bilateral | 653 | 653 |
| Multiple (stated) | 387 | 387 |
| Total | 28,551 | 28,551 |

#### VQA questions per family (Tab. 15)

| Questions | train | val | test | total | simple |
|---|---:|---:|---:|---:|---:|
| **Yes / no** | 3,952 | 488 | 446 | 4,886 | 222 |
| Presence | 2,710 | 348 | 318 | 3,376 | 222 |
| Size category | 418 | 56 | 44 | 518 | – |
| Relative position | 776 | 82 | 80 | 938 | – |
| Size compare | 48 | 2 | 4 | 54 | – |
| **Multiple choice** | 1,932 | 244 | 235 | 2,411 | 111 |
| Count | 416 | 53 | 48 | 517 | – |
| Region choice | 562 | 68 | 67 | 697 | – |
| Laterality | 389 | 54 | 46 | 489 | 111 |
| Absence choice | 360 | 33 | 40 | 433 | – |
| Size compare | 43 | 10 | 11 | 64 | – |
| Location | 97 | 18 | 11 | 126 | – |
| Largest | 65 | 8 | 12 | 85 | – |
| **Open** | 914 | 100 | 104 | 1,118 | – |
| Count | 400 | 43 | 48 | 491 | – |
| Laterality | 339 | 39 | 37 | 415 | – |
| Largest | 67 | 7 | 6 | 80 | – |
| Location | 108 | 11 | 13 | 132 | – |
| Total | 6,798 | 832 | 785 | 8,415 | 333 |

#### VQA questions per family and organ, all splits (Tab. 16)

| Questions | Lung | Total |
|---|---:|---:|
| **Yes / no** | 4,886 | 4,886 |
| Presence | 3,376 | 3,376 |
| Size category | 518 | 518 |
| Relative position | 938 | 938 |
| Size compare | 54 | 54 |
| **Multiple choice** | 2,411 | 2,411 |
| Count | 517 | 517 |
| Region choice | 697 | 697 |
| Laterality | 489 | 489 |
| Absence choice | 433 | 433 |
| Size compare | 64 | 64 |
| Location | 126 | 126 |
| Largest | 85 | 85 |
| **Open** | 1,118 | 1,118 |
| Count | 491 | 491 |
| Laterality | 415 | 415 |
| Largest | 80 | 80 |
| Location | 132 | 132 |
| Total | 8,415 | 8,415 |

</details>

### AbdomenAtlas 3.0

> **To fill**: the counts of a build from the current release of AbdomenAtlas 3.0 (build running). Its scans, lesions and prompts are the paper's without the RSNA scans; its questions and short subsets are drawn over the remaining scans. Built with the paper's anatomy masks, which are not released: a build with a new TotalSegmentator run may change a few prompts (step 3 of the [rebuild](lesioncompass.md#rebuild-lesionloc-bodyct)).

## Results

The paper's models on the full test split, scored by `lesioncompass benchmark`. On LIDC-IDRI, they are the paper's. On AbdomenAtlas 3.0, they leave out the RSNA scans: a scan's prompts, masks and lesions do not depend on the other scans, so the paper's predictions on the remaining scans give, without a new run, what the scorer gives on a build from the current release with the paper's anatomy masks (not released: a new TotalSegmentator run may change a few prompts). The fine-tuned models were trained on the paper's training split.

### Segmentation

nnU-Net (ResEnc-L, whole-organ lesions) reads no text: it segments every lesion of the organ, so its grounding benefit is zero.

Dice / F1 (%): the rows of `summary.csv` whose `organ` is `global`, with `scope` `pooled` for both datasets or the dataset's name ([Segmentation](benchmark.md#segmentation) in `docs/benchmark.md`); `summary.csv` gives them as fractions, `metrics.md` in %.

**Both datasets**, AbdomenAtlas 3.0 from its current release (6,066 test prompts):

| Model | All prompts | Whole organ | Grounded | Grounded (whole-organ pred.) | Grounding benefit |
|---|---:|---:|---:|---:|---:|
| **Zero-shot** | | | | | |
| VoxTell v1.1 | 35.5 / 40.7 | 42.9 / 44.4 | 33.9 / 39.9 | 25.2 / 28.4 | 8.7 / 11.6 |
| SAT-Pro | 1.7 / 1.6 | 7.9 / 8.3 | 0.3 / 0.2 | 5.8 / 6.5 | -5.5 / -6.3 |
| SegVol | 5.4 / 3.9 | 13.0 / 10.0 | 3.8 / 2.6 | 7.9 / 6.0 | -4.1 / -3.4 |
| BiomedParse v2 | 10.7 / 5.2 | 25.1 / 9.6 | 7.6 / 4.3 | 12.6 / 5.1 | -5.0 / -0.9 |
| MedSAM3 | 6.5 / 3.4 | 12.3 / 6.5 | 5.2 / 2.7 | 5.3 / 3.5 | -0.1 / -0.8 |
| Text3DSAM | 3.4 / 2.2 | 5.4 / 2.7 | 2.9 / 2.1 | 2.1 / 1.2 | 0.8 / 1.0 |
| **Fine-tuned** | | | | | |
| VoxTell v1.1 | 53.5 / 58.7 | 59.1 / 63.2 | 52.3 / 57.7 | 35.4 / 39.4 | 16.8 / 18.3 |
| SAT-Pro | 42.1 / 48.9 | 53.4 / 60.9 | 39.7 / 46.3 | 32.3 / 38.3 | 7.4 / 8.0 |
| SegVol | 34.8 / 33.2 | 43.5 / 40.2 | 32.9 / 31.8 | 25.4 / 24.3 | 7.5 / 7.4 |
| nnFoundation-CNN (EmbeddingGemma-300M (medical)) | 43.4 / 45.2 | 55.4 / 57.2 | 40.8 / 42.7 | 32.7 / 35.2 | 8.0 / 7.5 |
| nnU-Net (ResEnc-L, whole-organ lesions) | 35.9 / 36.6 | 53.1 / 53.1 | 32.2 / 33.1 | 32.2 / 33.0 | 0.0 / 0.0 |

**AbdomenAtlas 3.0**, current release (3,421 test prompts):

| Model | All prompts | Whole organ | Grounded | Grounded (whole-organ pred.) | Grounding benefit |
|---|---:|---:|---:|---:|---:|
| **Zero-shot** | | | | | |
| VoxTell v1.1 | 36.0 / 40.0 | 43.7 / 45.1 | 34.1 / 38.8 | 25.7 / 29.1 | 8.5 / 9.7 |
| SAT-Pro | 1.6 / 1.5 | 6.6 / 6.8 | 0.4 / 0.2 | 4.4 / 4.8 | -4.0 / -4.5 |
| SegVol | 6.0 / 4.3 | 13.9 / 11.0 | 4.1 / 2.7 | 8.4 / 6.6 | -4.3 / -3.8 |
| BiomedParse v2 | 13.2 / 6.5 | 28.1 / 10.9 | 9.6 / 5.4 | 14.6 / 6.2 | -5.0 / -0.7 |
| MedSAM3 | 8.1 / 3.6 | 14.4 / 7.1 | 6.6 / 2.8 | 6.9 / 3.9 | -0.3 / -1.1 |
| Text3DSAM | 4.3 / 2.9 | 6.4 / 3.2 | 3.8 / 2.8 | 2.8 / 1.5 | 1.1 / 1.3 |
| **Fine-tuned** | | | | | |
| VoxTell v1.1 | 52.3 / 57.4 | 57.6 / 62.0 | 51.1 / 56.3 | 33.0 / 37.2 | 18.1 / 19.1 |
| SAT-Pro | 43.0 / 49.7 | 54.0 / 61.6 | 40.4 / 46.8 | 32.0 / 38.3 | 8.4 / 8.5 |
| SegVol | 36.9 / 35.5 | 46.2 / 42.6 | 34.7 / 33.8 | 26.6 / 25.5 | 8.2 / 8.3 |
| nnFoundation-CNN (EmbeddingGemma-300M (medical)) | 43.1 / 45.2 | 53.6 / 55.8 | 40.5 / 42.7 | 30.0 / 32.7 | 10.6 / 10.0 |
| nnU-Net (ResEnc-L, whole-organ lesions) | 35.5 / 37.0 | 53.0 / 53.7 | 31.4 / 33.0 | 31.4 / 33.0 | 0.0 / 0.0 |

> **To check**: that the rebuild's prompts are the paper's on the remaining scans (build running).

**LIDC-IDRI** (2,645 test prompts):

| Model | All prompts | Whole organ | Grounded | Grounded (whole-organ pred.) | Grounding benefit |
|---|---:|---:|---:|---:|---:|
| **Zero-shot** | | | | | |
| VoxTell v1.1 | 33.7 / 43.2 | 38.6 / 41.0 | 33.1 / 43.5 | 23.6 / 26.1 | 9.5 / 17.5 |
| SAT-Pro | 1.8 / 2.0 | 14.6 / 16.2 | 0.1 / 0.1 | 10.3 / 12.0 | -10.2 / -11.9 |
| SegVol | 3.5 / 2.4 | 8.3 / 4.9 | 2.8 / 2.0 | 6.2 / 4.1 | -3.4 / -2.1 |
| BiomedParse v2 | 2.0 / 0.8 | 8.7 / 2.4 | 1.1 / 0.6 | 6.0 / 1.9 | -4.9 / -1.3 |
| MedSAM3 | 1.0 / 2.5 | 0.8 / 3.5 | 1.0 / 2.4 | 0.4 / 2.2 | 0.6 / 0.1 |
| Text3DSAM | 0.1 / 0.0 | 0.0 / 0.0 | 0.1 / 0.0 | 0.0 / 0.0 | 0.1 / 0.0 |
| **Fine-tuned** | | | | | |
| VoxTell v1.1 | 57.4 / 63.0 | 66.8 / 69.6 | 56.1 / 62.1 | 43.2 / 46.3 | 12.9 / 15.8 |
| SAT-Pro | 39.1 / 46.2 | 49.8 / 56.9 | 37.6 / 44.7 | 33.1 / 38.4 | 4.5 / 6.3 |
| SegVol | 27.3 / 25.4 | 28.9 / 26.8 | 27.1 / 25.2 | 21.6 / 20.6 | 5.5 / 4.6 |
| nnFoundation-CNN (EmbeddingGemma-300M (medical)) | 44.5 / 45.3 | 64.9 / 64.8 | 41.6 / 42.6 | 41.6 / 43.1 | -0.0 / -0.6 |
| nnU-Net (ResEnc-L, whole-organ lesions) | 37.3 / 35.2 | 53.7 / 50.0 | 35.0 / 33.1 | 34.9 / 32.9 | 0.1 / 0.2 |

> **To fill**: the short split, once the rebuild's short subset is known.

### VQA

Accuracy (%) ([VQA](benchmark.md#vqa) in `docs/benchmark.md`). Micro: over the main questions; Macro: mean of the formats. NV-Reason-CT, no reasoning: the model asked to answer without its reasoning. VQA Agent: Claude Opus 5.5 as an agent that inspects the scan through a viewer. + LoRA: fine-tuned on the training questions with LoRA.

**Both datasets**, AbdomenAtlas 3.0 from its current release:

> **To fill**: a build from the current release draws its questions over the remaining scans, so part of them differ from the paper's and need new answers (measurement running).

**AbdomenAtlas 3.0**, current release:

> **To fill**: as above.

**LIDC-IDRI** (785 test questions):

| Model | Simple | Closed | MCQ | Open | Micro | Macro |
|---|---:|---:|---:|---:|---:|---:|
| **Zero-shot** | | | | | | |
| RadFM | 40.7 | 49.3 | 6.6 | 25.0 | 33.2 | 27.0 |
| M3D-LaMed | 48.1 | 51.6 | 23.5 | 19.2 | 38.8 | 31.4 |
| Med3DVLM | 40.7 | 50.0 | 32.7 | 29.8 | 42.1 | 37.5 |
| Hulu-Med-7B | 59.3 | 54.4 | 45.1 | 35.6 | 49.1 | 45.0 |
| NV-Reason-CT | 85.2 | 54.2 | 50.4 | 37.5 | 50.8 | 47.4 |
| NV-Reason-CT, no reasoning | 85.2 | 56.1 | 48.2 | 45.2 | 52.2 | 49.8 |
| VQA Agent | 70.4 | 66.1 | 54.0 | 39.4 | 58.8 | 53.2 |
| **Fine-tuned** | | | | | | |
| M3D-LaMed + LoRA | 63.0 | 49.8 | 34.5 | 48.1 | 45.0 | 44.1 |
| Med3DVLM + LoRA | 48.1 | 50.5 | 43.4 | 46.2 | 47.8 | 46.7 |
| Hulu-Med-7B + LoRA | 66.7 | 60.7 | 51.3 | 60.6 | 57.9 | 57.6 |
| NV-Reason-CT + LoRA | 88.9 | 72.0 | 61.5 | 62.5 | 67.5 | 65.3 |
| nnFoundation-CNN | 74.1 | 51.6 | 41.6 | – | – | – |
| Per-question-type prior | 55.6 | 50.0 | 40.7 | 50.0 | 47.2 | 46.9 |

nnFoundation-CNN answers no open question, so it has no open, micro or macro score, as in the paper.
