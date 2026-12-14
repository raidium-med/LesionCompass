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

The LIDC-IDRI part of LesionLoc-BodyCT is released on Hugging Face,
[raidium/LesionLoc-BodyCT](https://huggingface.co/datasets/raidium/LesionLoc-BodyCT), every split with its ground
truth; the benchmark is the test split.

| Dataset | Scans (train / val / test) | Prompts | Questions |
|---|---|---:|---:|
| LIDC-IDRI | 686 / 82 / 82 | 28,551 | 8,415 |

The AbdomenAtlas 3.0 part is not released for now, for licensing reasons. Build it with LesionCompass from
AbdomenAtlas 3.0's own release ([how](lesioncompass/README.md#rebuild-lesionloc-bodyct)), then score it beside
LIDC-IDRI ([benchmark README](benchmark/README.md#data)). Since 10 December 2026, AbdomenAtlas 3.0 no longer
distributes the CTs it took from RSNA 2023 Abdominal Trauma Detection: a build lacks the 327 scans made from them, 33
of which were in the test split, so its results differ from the paper's AbdomenAtlas 3.0 tables.

## Quick start

```bash
hf download raidium/LesionLoc-BodyCT --repo-type dataset --local-dir data
pip install "git+https://github.com/raidium-med/LesionCompass#subdirectory=benchmark"
lesionloc-bodyct seg --data-dir data --pred <masks dir or zip> --out results/seg
lesionloc-bodyct vqa --data-dir data --pred <answers.jsonl or zip> --out results/vqa
```

To score AbdomenAtlas 3.0 too, build it into `data/` first: the scorer scores every dataset folder it finds there.

The [benchmark README](benchmark/README.md) gives the submission formats and the metrics. The
[LesionCompass README](lesioncompass/README.md) says how the dataset was built, how to rebuild it, and how to apply the
method to another dataset.

## License

The code is under the Apache 2.0 license ([LICENSE](LICENSE)). The released data, LIDC-IDRI's, keep the license of
their source, CC BY 3.0. An AbdomenAtlas 3.0 part built from its release falls under its license, CC BY-NC-SA 4.0,
for non-commercial use. The dataset card lists the references to cite.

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
