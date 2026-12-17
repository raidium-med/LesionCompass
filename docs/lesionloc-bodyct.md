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

A build from the current release of AbdomenAtlas 3.0 with the paper's anatomy masks gives these counts. Its scans, lesions, prompts and masks are the paper's without the RSNA scans. Its questions, short subsets and per-question-type prior are drawn over the remaining scans, so part of them differ from the paper's: 157 of its 3,006 test questions were not in the paper. The anatomy masks are not released: a build with a new TotalSegmentator run may change a few prompts (step 3 of the [rebuild](lesioncompass.md#rebuild-lesionloc-bodyct)).

#### Size (Tab. 11)

| Count | train | val | test | total | short val | short test |
|---|---:|---:|---:|---:|---:|---:|
| CT scans | 2,292 | 440 | 348 | 3,080 | 440 | 348 |
| Lesions | 8,878 | 1,406 | 1,332 | 11,616 | 1,406 | 1,329 |
| Text prompts | 23,111 | 4,107 | 3,421 | 30,639 | 1,264 | 1,007 |
| VQA questions | 19,162 | 3,574 | 3,006 | 25,742 | 1,077 | 867 |

<details>
<summary>Lesions per organ, prompts per category and organ, questions per family and organ</summary>

#### Lesions per organ (Tab. 12)

| Lesions | train | val | test | total | short val | short test |
|---|---:|---:|---:|---:|---:|---:|
| Liver | 4,356 | 606 | 678 | 5,640 | 606 | 675 |
| Kidney | 3,706 | 673 | 524 | 4,903 | 673 | 524 |
| Pancreas | 672 | 109 | 107 | 888 | 109 | 107 |
| Colon | 144 | 18 | 23 | 185 | 18 | 23 |
| Total | 8,878 | 1,406 | 1,332 | 11,616 | 1,406 | 1,329 |

#### Text prompts per category (Tab. 13)

| Prompts | train | val | test | total | short val | short test |
|---|---:|---:|---:|---:|---:|---:|
| **Whole organ** | 5,108 | 926 | 754 | 6,788 | 557 | 445 |
| Organ (name) | 1,690 | 287 | 239 | 2,216 | 144 | 121 |
| Organ (adjective) | 2,947 | 557 | 445 | 3,949 | 331 | 254 |
| Bilateral | 471 | 82 | 70 | 623 | 82 | 70 |
| **Single lesion** | 13,623 | 2,469 | 2,048 | 18,140 | 529 | 418 |
| Region | 5,201 | 975 | 759 | 6,935 | 171 | 130 |
| Region + Position (optional) | 2,900 | 515 | 442 | 3,857 | 46 | 34 |
| Region + Position (required) | 765 | 123 | 115 | 1,003 | 32 | 23 |
| Region + Size | 4,757 | 856 | 732 | 6,345 | 280 | 231 |
| **Multiple lesions** | 4,380 | 712 | 619 | 5,711 | 178 | 144 |
| Region | 3,372 | 548 | 480 | 4,400 | 97 | 78 |
| Region + Position | 616 | 92 | 75 | 783 | 32 | 27 |
| Multiple (stated) | 392 | 72 | 64 | 528 | 49 | 39 |
| Total | 23,111 | 4,107 | 3,421 | 30,639 | 1,264 | 1,007 |

#### Text prompts per category and organ, all splits (Tab. 14)

| Prompts | Liver | Kidney | Pancreas | Colon | Total |
|---|---:|---:|---:|---:|---:|
| **Whole organ** | 2,560 | 2,356 | 1,514 | 358 | 6,788 |
| Organ (name) | 1,280 | – | 757 | 179 | 2,216 |
| Organ (adjective) | 1,280 | 1,733 | 757 | 179 | 3,949 |
| Bilateral | – | 623 | – | – | 623 |
| **Single lesion** | 13,292 | 3,867 | 796 | 185 | 18,140 |
| Region | 5,537 | 1,398 | – | – | 6,935 |
| Region + Position (optional) | 3,857 | – | – | – | 3,857 |
| Region + Position (required) | 1,003 | – | – | – | 1,003 |
| Region + Size | 2,895 | 2,469 | 796 | 185 | 6,345 |
| **Multiple lesions** | 4,187 | 1,524 | – | – | 5,711 |
| Region | 3,404 | 996 | – | – | 4,400 |
| Region + Position | 783 | – | – | – | 783 |
| Multiple (stated) | – | 528 | – | – | 528 |
| Total | 20,039 | 7,747 | 2,310 | 543 | 30,639 |

#### VQA questions per family (Tab. 15)

| Questions | train | val | test | total | simple |
|---|---:|---:|---:|---:|---:|
| **Yes / no** | 11,458 | 2,090 | 1,784 | 15,332 | 1,560 |
| Presence | 8,842 | 1,570 | 1,382 | 11,794 | 1,560 |
| Size category | 1,520 | 316 | 266 | 2,102 | – |
| Relative position | 858 | 160 | 96 | 1,114 | – |
| Size compare | 238 | 44 | 40 | 322 | – |
| **Multiple choice** | 5,846 | 1,097 | 907 | 7,850 | 1,038 |
| Organ choice | 2,560 | 450 | 370 | 3,380 | 778 |
| Count | 902 | 191 | 177 | 1,270 | – |
| Region choice | 766 | 139 | 99 | 1,004 | – |
| Laterality | 789 | 175 | 146 | 1,110 | 260 |
| Absence choice | 384 | 70 | 62 | 516 | – |
| Size compare | 248 | 39 | 35 | 322 | – |
| Location | 143 | 26 | 12 | 181 | – |
| Largest | 54 | 7 | 6 | 67 | – |
| **Open** | 1,858 | 387 | 315 | 2,560 | – |
| Count | 922 | 202 | 149 | 1,273 | – |
| Laterality | 555 | 120 | 99 | 774 | – |
| Largest | 244 | 40 | 49 | 333 | – |
| Location | 137 | 25 | 18 | 180 | – |
| Total | 19,162 | 3,574 | 3,006 | 25,742 | 2,598 |

#### VQA questions per family and organ, all splits (Tab. 16)

| Questions | Liver | Kidney | Pancreas | Colon | Across | Total |
|---|---:|---:|---:|---:|---:|---:|
| **Yes / no** | 6,616 | 5,803 | 2,213 | 507 | 193 | 15,332 |
| Presence | 4,632 | 4,720 | 1,935 | 507 | – | 11,794 |
| Size category | 780 | 1,044 | 278 | – | – | 2,102 |
| Relative position | 1,114 | – | – | – | – | 1,114 |
| Size compare | 90 | 39 | – | – | 193 | 322 |
| **Multiple choice** | 3,215 | 3,294 | 896 | 248 | 197 | 7,850 |
| Organ choice | 1,004 | 1,298 | 838 | 240 | – | 3,380 |
| Count | 360 | 844 | 58 | 8 | – | 1,270 |
| Region choice | 1,004 | – | – | – | – | 1,004 |
| Laterality | – | 1,110 | – | – | – | 1,110 |
| Absence choice | 516 | – | – | – | – | 516 |
| Size compare | 83 | 42 | – | – | 197 | 322 |
| Location | 181 | – | – | – | – | 181 |
| Largest | 67 | – | – | – | – | 67 |
| **Open** | 618 | 1,867 | 63 | 12 | – | 2,560 |
| Count | 364 | 834 | 63 | 12 | – | 1,273 |
| Laterality | – | 774 | – | – | – | 774 |
| Largest | 74 | 259 | – | – | – | 333 |
| Location | 180 | – | – | – | – | 180 |
| Total | 10,449 | 10,964 | 3,172 | 767 | 390 | 25,742 |

</details>

## Results

The paper's models on the test split, scored by `lesioncompass benchmark`. On LIDC-IDRI, they are the paper's. On AbdomenAtlas 3.0, they are scored on the build above:

- segmentation: its prompts and masks are the paper's on the remaining scans, so the scores come from the paper's predictions on them;
- VQA: the 2,849 test questions asked as in the paper keep the paper's answers, and the 157 new ones were answered by the same models, with the paper's code, weights and settings. Asked again 30 of the paper's questions, the models gave the paper's answers to all of them, except the VQA agent, whose answers are sampled: it gave the paper's answer to 25.

The fine-tuned models were trained on the paper's training split.

### Segmentation

nnU-Net (ResEnc-L, whole-organ lesions) reads no text: it segments every lesion of the organ, so its grounding benefit is zero.

Dice / F1 (%): the rows of `summary.csv` whose `organ` is `global`, with `scope` `pooled` for both datasets or the dataset's name ([Segmentation](benchmark.md#segmentation) in `docs/benchmark.md`); `summary.csv` gives them as fractions, `metrics.md` in %.

#### Full test split

**Both datasets** (6,066 test prompts):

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

**AbdomenAtlas 3.0** (3,421 test prompts):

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

#### Short test split

`--subset short` ([Splits and subsets](benchmark.md#splits-and-subsets) in `docs/benchmark.md`).

**Both datasets** (1,215 test prompts):

| Model | All prompts | Whole organ | Grounded | Grounded (whole-organ pred.) | Grounding benefit |
|---|---:|---:|---:|---:|---:|
| **Zero-shot** | | | | | |
| VoxTell v1.1 | 38.4 / 42.8 | 42.9 / 44.4 | 35.1 / 41.6 | 29.9 / 34.3 | 5.1 / 7.3 |
| SAT-Pro | 3.0 / 3.2 | 6.7 / 7.3 | 0.1 / 0.1 | 4.0 / 4.8 | -3.9 / -4.7 |
| SegVol | 8.6 / 6.2 | 13.0 / 10.3 | 5.2 / 3.2 | 9.0 / 7.4 | -3.8 / -4.2 |
| BiomedParse v2 | 17.4 / 7.4 | 26.0 / 10.0 | 10.7 / 5.4 | 16.8 / 6.8 | -6.1 / -1.4 |
| MedSAM3 | 9.2 / 4.5 | 11.9 / 6.2 | 7.1 / 3.1 | 7.3 / 4.0 | -0.1 / -0.9 |
| Text3DSAM | 5.2 / 3.0 | 5.5 / 2.7 | 4.9 / 3.2 | 3.5 / 2.0 | 1.4 / 1.1 |
| **Fine-tuned** | | | | | |
| VoxTell v1.1 | 57.5 / 63.4 | 59.0 / 63.0 | 56.4 / 63.7 | 43.9 / 49.4 | 12.5 / 14.2 |
| SAT-Pro | 48.9 / 57.3 | 53.4 / 60.9 | 45.5 / 54.6 | 39.9 / 48.5 | 5.6 / 6.1 |
| SegVol | 41.0 / 39.2 | 43.8 / 40.6 | 38.9 / 38.2 | 31.8 / 31.2 | 7.1 / 7.0 |
| nnFoundation-CNN (EmbeddingGemma-300M (medical)) | 50.1 / 53.1 | 55.4 / 57.4 | 46.1 / 49.9 | 41.2 / 44.9 | 4.9 / 5.0 |
| nnU-Net (ResEnc-L, whole-organ lesions) | 45.3 / 46.4 | 53.1 / 53.1 | 39.3 / 41.2 | 39.3 / 41.2 | 0.0 / 0.0 |

**AbdomenAtlas 3.0** (1,007 test prompts):

| Model | All prompts | Whole organ | Grounded | Grounded (whole-organ pred.) | Grounding benefit |
|---|---:|---:|---:|---:|---:|
| **Zero-shot** | | | | | |
| VoxTell v1.1 | 38.9 / 42.6 | 44.3 / 45.7 | 34.7 / 40.1 | 30.8 / 35.6 | 3.8 / 4.4 |
| SAT-Pro | 3.2 / 3.4 | 7.2 / 7.7 | 0.1 / 0.1 | 4.3 / 5.0 | -4.1 / -5.0 |
| SegVol | 9.2 / 6.8 | 14.0 / 11.3 | 5.3 / 3.2 | 9.4 / 7.9 | -4.1 / -4.7 |
| BiomedParse v2 | 19.6 / 8.5 | 28.2 / 11.1 | 12.7 / 6.4 | 18.3 / 7.7 | -5.6 / -1.3 |
| MedSAM3 | 10.7 / 4.7 | 13.8 / 6.7 | 8.3 / 3.1 | 8.7 / 4.4 | -0.4 / -1.3 |
| Text3DSAM | 6.2 / 3.6 | 6.5 / 3.2 | 6.0 / 3.9 | 4.3 / 2.5 | 1.7 / 1.4 |
| **Fine-tuned** | | | | | |
| VoxTell v1.1 | 56.4 / 62.1 | 57.7 / 61.8 | 55.4 / 62.3 | 42.5 / 48.4 | 12.9 / 13.9 |
| SAT-Pro | 50.0 / 58.3 | 54.0 / 61.6 | 46.7 / 55.6 | 40.6 / 49.3 | 6.1 / 6.3 |
| SegVol | 43.3 / 41.6 | 46.4 / 43.0 | 40.8 / 40.4 | 33.6 / 33.4 | 7.2 / 7.0 |
| nnFoundation-CNN (EmbeddingGemma-300M (medical)) | 49.1 / 52.7 | 53.6 / 55.9 | 45.4 / 50.1 | 39.4 / 43.8 | 6.1 / 6.4 |
| nnU-Net (ResEnc-L, whole-organ lesions) | 45.2 / 47.0 | 53.0 / 53.7 | 39.0 / 41.8 | 39.0 / 41.8 | 0.0 / 0.0 |

**LIDC-IDRI** (208 test prompts):

| Model | All prompts | Whole organ | Grounded | Grounded (whole-organ pred.) | Grounding benefit |
|---|---:|---:|---:|---:|---:|
| **Zero-shot** | | | | | |
| VoxTell v1.1 | 36.2 / 44.2 | 35.3 / 37.6 | 36.8 / 48.5 | 26.0 / 28.1 | 10.9 / 20.3 |
| SAT-Pro | 1.6 / 2.0 | 4.0 / 5.0 | 0.0 / 0.0 | 2.7 / 3.7 | -2.7 / -3.7 |
| SegVol | 6.0 / 3.7 | 7.8 / 4.7 | 4.9 / 3.0 | 7.2 / 5.1 | -2.3 / -2.1 |
| BiomedParse v2 | 6.7 / 2.2 | 13.9 / 4.4 | 2.0 / 0.8 | 10.2 / 3.1 | -8.2 / -2.3 |
| MedSAM3 | 1.6 / 3.4 | 1.1 / 3.5 | 1.9 / 3.3 | 0.8 / 2.1 | 1.1 / 1.2 |
| Text3DSAM | 0.1 / 0.0 | 0.0 / 0.0 | 0.1 / 0.0 | 0.0 / 0.0 | 0.1 / 0.0 |
| **Fine-tuned** | | | | | |
| VoxTell v1.1 | 63.1 / 69.6 | 66.6 / 69.2 | 60.7 / 69.9 | 50.1 / 54.3 | 10.7 / 15.6 |
| SAT-Pro | 44.0 / 52.7 | 49.8 / 57.2 | 40.1 / 49.7 | 36.8 / 44.6 | 3.4 / 5.1 |
| SegVol | 30.1 / 28.1 | 29.6 / 27.5 | 30.4 / 28.5 | 23.4 / 21.5 | 6.9 / 7.0 |
| nnFoundation-CNN (EmbeddingGemma-300M (medical)) | 55.3 / 55.3 | 64.9 / 65.6 | 49.0 / 48.6 | 49.1 / 49.9 | -0.2 / -1.3 |
| nnU-Net (ResEnc-L, whole-organ lesions) | 45.8 / 43.0 | 53.7 / 50.0 | 40.6 / 38.5 | 40.6 / 38.5 | -0.0 / 0.0 |

### VQA

Accuracy (%) ([VQA](benchmark.md#vqa) in `docs/benchmark.md`), on the full test split. Micro: over the main questions; Macro: mean of the formats. NV-Reason-CT, no reasoning: the model asked to answer without its reasoning. VQA Agent: Claude Opus 5.5 as an agent that inspects the scan through a viewer. + LoRA: fine-tuned on the training questions with LoRA.

**Both datasets** (3,791 test questions):

| Model | Simple | Closed | MCQ | Open | Micro | Macro |
|---|---:|---:|---:|---:|---:|---:|
| **Zero-shot** | | | | | | |
| RadFM | 31.1 | 48.9 | 5.8 | 25.3 | 33.6 | 26.6 |
| M3D-LaMed | 48.9 | 50.4 | 28.0 | 27.0 | 41.1 | 35.2 |
| Med3DVLM | 47.1 | 51.1 | 32.0 | 31.3 | 43.2 | 38.1 |
| Hulu-Med-7B | 66.2 | 56.9 | 44.0 | 39.4 | 51.0 | 46.7 |
| NV-Reason-CT | 67.6 | 58.7 | 48.0 | 31.0 | 52.2 | 45.9 |
| NV-Reason-CT, no reasoning | 66.5 | 60.7 | 46.5 | 35.8 | 53.6 | 47.7 |
| VQA Agent | 75.0 | 69.6 | 55.3 | 45.6 | 62.5 | 56.8 |
| **Fine-tuned** | | | | | | |
| M3D-LaMed + LoRA | 69.9 | 59.5 | 50.5 | 46.5 | 55.3 | 52.2 |
| Med3DVLM + LoRA | 67.6 | 58.3 | 52.5 | 46.8 | 55.3 | 52.6 |
| Hulu-Med-7B + LoRA | 80.3 | 68.8 | 59.3 | 55.1 | 64.4 | 61.1 |
| NV-Reason-CT + LoRA | 78.7 | 73.2 | 63.2 | 58.5 | 68.5 | 64.9 |
| nnFoundation-CNN | 65.7 | 59.0 | 49.5 | – | – | – |
| Per-question-type prior | 49.5 | 50.0 | 47.3 | 47.7 | 49.0 | 48.3 |

**AbdomenAtlas 3.0** (3,006 test questions):

| Model | Simple | Closed | MCQ | Open | Micro | Macro |
|---|---:|---:|---:|---:|---:|---:|
| **Zero-shot** | | | | | | |
| RadFM | 30.4 | 48.7 | 5.5 | 25.4 | 33.6 | 26.6 |
| M3D-LaMed | 49.0 | 50.1 | 29.4 | 29.5 | 41.8 | 36.4 |
| Med3DVLM | 47.6 | 51.4 | 31.8 | 31.7 | 43.5 | 38.3 |
| Hulu-Med-7B | 66.8 | 57.5 | 43.7 | 40.6 | 51.6 | 47.3 |
| NV-Reason-CT | 66.2 | 59.9 | 47.2 | 28.9 | 52.6 | 45.3 |
| NV-Reason-CT, no reasoning | 65.0 | 61.9 | 46.0 | 32.7 | 53.9 | 46.9 |
| VQA Agent | 75.4 | 70.6 | 55.7 | 47.6 | 63.6 | 58.0 |
| **Fine-tuned** | | | | | | |
| M3D-LaMed + LoRA | 70.5 | 62.1 | 55.3 | 46.0 | 58.3 | 54.5 |
| Med3DVLM + LoRA | 69.1 | 60.5 | 55.3 | 47.0 | 57.4 | 54.2 |
| Hulu-Med-7B + LoRA | 81.4 | 71.0 | 61.7 | 53.3 | 66.3 | 62.0 |
| NV-Reason-CT + LoRA | 77.9 | 73.5 | 63.7 | 57.1 | 68.8 | 64.8 |
| nnFoundation-CNN | 65.0 | 61.0 | 51.8 | – | – | – |
| Per-question-type prior | 49.0 | 50.1 | 49.2 | 47.0 | 49.5 | 48.8 |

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
