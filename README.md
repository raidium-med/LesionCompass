# LesionCompass

LesionCompass turns a lesion segmentation dataset into text prompts and questions that designate lesions by where they
lie: "nodules in the right upper lobe", "lesions in both kidneys", "Is there a lesion in the left kidney?". Each prompt
designates exactly its target lesions, so a model that ignores the stated location is penalized.

LesionLoc-BodyCT is the benchmark LesionCompass built from two public CT datasets, LIDC-IDRI (lung nodules) and
AbdomenAtlas 3.0 (liver, kidney, pancreas and colon lesions). It has two tasks, scored apart:

- **Location-grounded segmentation**: segment the lesions a prompt designates.
- **3D CT VQA**: answer yes / no, multiple-choice and open questions about the lesions of a scan.

The paper:
[LesionCompass: Probing Location Understanding in Text-Prompted 3D Medical Models](https://arxiv.org/abs/2612.18862).

## Repository

| Folder | Contents |
|---|---|
| [`benchmark/`](benchmark/) | The scorer (`lesionloc-bodyct seg`, `lesionloc-bodyct vqa`) and the data format, [`DATA_FORMAT.md`](benchmark/DATA_FORMAT.md) |
| [`lesioncompass/`](lesioncompass/) | The method, the converters of LIDC-IDRI and AbdomenAtlas 3.0, and the build of LesionLoc-BodyCT |

## Dataset

LesionLoc-BodyCT is released on Hugging Face,
[raidium/LesionLoc-BodyCT](https://huggingface.co/datasets/raidium/LesionLoc-BodyCT), every split with its ground
truth; the benchmark is the test split.

| Dataset | Scans (train / val / test) | Prompts | Questions |
|---|---|---:|---:|
| LIDC-IDRI | 686 / 82 / 82 | 28,551 | 8,415 |
| AbdomenAtlas 3.0 | 2,292 / 440 / 348 | 30,639 | 26,389 |

On 10 December 2026, AbdomenAtlas 3.0 stopped distributing the CTs it took from RSNA 2023 Abdominal Trauma Detection.
The release leaves out the 327 scans built from them, 33 of which were in the test split, so its results on
AbdomenAtlas 3.0 differ from the paper's tables; LIDC-IDRI is unchanged. The
[benchmark README](benchmark/README.md#data) gives the details.

## Quick start

```bash
hf download raidium/LesionLoc-BodyCT --repo-type dataset --local-dir data
pip install "git+https://github.com/raidium-med/LesionCompass#subdirectory=benchmark"
lesionloc-bodyct seg --data-dir data --pred <masks dir or zip> --out results/seg
lesionloc-bodyct vqa --data-dir data --pred <answers.jsonl or zip> --out results/vqa
```

The [benchmark README](benchmark/README.md) gives the submission formats and the metrics. The
[LesionCompass README](lesioncompass/README.md) says how the dataset was built, how to rebuild it, and how to apply the
method to another dataset.

## License

The code is under the Apache 2.0 license ([LICENSE](LICENSE)). The data keep the licenses of their sources: LIDC-IDRI
is under CC BY 3.0, AbdomenAtlas 3.0 under CC BY-NC-SA 4.0, for non-commercial use. The dataset card lists the
references to cite.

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
