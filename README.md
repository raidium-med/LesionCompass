# LesionCompass

LesionCompass turns a lesion segmentation dataset into text prompts and questions that designate lesions by where they lie: "nodules in the right upper lobe", "lesions in both kidneys", "Is there a lesion in the left kidney?". Each prompt designates exactly its target lesions, so a model that ignores the stated location is penalized.

The LesionCompass Benchmark scores a model on a dataset that LesionCompass built. It has two tasks, scored apart:

- **Location-grounded segmentation**: segment the lesions a prompt designates.
- **3D CT VQA**: answer yes / no, multiple-choice and open questions about the lesions of a scan.

LesionLoc-BodyCT is the paper's dataset, which LesionCompass built from two public CT datasets, LIDC-IDRI (lung nodules) and AbdomenAtlas 3.0 (liver, kidney, pancreas and colon lesions).

The paper: [LesionCompass: Probing Location Understanding in Text-Prompted 3D Medical Models](https://arxiv.org/abs/2612.18862).

## Repository

| Folder | Contents |
|---|---|
| [`src/lesioncompass/`](src/lesioncompass/) | The method, the converters of LIDC-IDRI and AbdomenAtlas 3.0 (`lesioncompass convert`), and the build of LesionLoc-BodyCT (`lesioncompass anatomy`, `lesioncompass build`) |
| [`src/lesioncompass/benchmark/`](src/lesioncompass/benchmark/) | The scorer of the LesionCompass Benchmark (`lesioncompass benchmark seg`, `lesioncompass benchmark vqa`) and its statistics (`lesioncompass benchmark stats`) |
| [`docs/`](docs/) | The LesionCompass Benchmark ([`benchmark.md`](docs/benchmark.md)), its data format ([`DATA_FORMAT.md`](docs/DATA_FORMAT.md)), the method ([`lesioncompass.md`](docs/lesioncompass.md)), and LesionLoc-BodyCT's counts and reference results ([`lesionloc-bodyct.md`](docs/lesionloc-bodyct.md)) |

## Install

One command, `lesioncompass`, runs both the method and the scorer of the benchmark (Python 3.11 or later). In a clone:

```bash
git clone https://github.com/raidium-med/LesionCompass && cd LesionCompass
uv sync               # the benchmark: enough to score a model
uv sync --all-extras  # or everything: the benchmark and the method
```

A plain `uv sync` is enough for the benchmark. The method also needs two extras, which `--all-extras` installs: TotalSegmentator, to segment the anatomy (`anatomy`, about 3 GB with PyTorch and CUDA), and pylidc and dcm2niix, to convert LIDC-IDRI (`lidc`). `uv sync` creates the environment, `.venv/`, from the lock file, and `uv run lesioncompass ...` runs a command in it from the repository root (or `lesioncompass ...` after `source .venv/bin/activate`). `uv run` keeps what a sync installed, but a later `uv sync` without `--all-extras` removes the extras.

Without a clone, `pip install "git+https://github.com/raidium-med/LesionCompass"` installs the benchmark, as in the [Quick start](#quick-start).

## Dataset

The LIDC-IDRI part of LesionLoc-BodyCT is released on Hugging Face, [raidium/LesionLoc-BodyCT](https://huggingface.co/datasets/raidium/LesionLoc-BodyCT), every split with its ground truth; the benchmark scores its test split.

| Dataset | Scans (train / val / test) | Prompts | Questions |
|---|---|---:|---:|
| LIDC-IDRI | 686 / 82 / 82 | 28,551 | 8,415 |

The AbdomenAtlas 3.0 part is not released for now, for licensing reasons. Build it with LesionCompass from AbdomenAtlas 3.0's own release ([Rebuild LesionLoc-BodyCT](docs/lesioncompass.md#rebuild-lesionloc-bodyct) in `docs/lesioncompass.md`), then score it beside LIDC-IDRI. Such a build lacks the 327 scans whose CTs AbdomenAtlas 3.0 no longer distributes, so its results differ from the paper's ([LesionLoc-BodyCT](docs/benchmark.md#lesionloc-bodyct) in `docs/benchmark.md`).

## Quick start

```bash
hf download raidium/LesionLoc-BodyCT --repo-type dataset --local-dir data
pip install "git+https://github.com/raidium-med/LesionCompass"
lesioncompass benchmark seg --data-dir data --pred <masks dir or zip> --out results/seg
lesioncompass benchmark vqa --data-dir data --pred <answers.jsonl or zip> --out results/vqa
```

`hf` is the Hugging Face CLI (`pip install -U huggingface_hub`). The download is 75 GB, 67 GB of which are CTs: `--exclude "*/images/*"` leaves them out on a machine that only scores.

To score AbdomenAtlas 3.0 too, build it into `data/` first: the scorer scores every dataset folder it finds there. A dataset that LesionCompass built from other data is scored in the same way ([Another dataset](docs/benchmark.md#another-dataset) in `docs/benchmark.md`).

`lesioncompass benchmark stats --data-dir data` prints what `data/` holds. [`lesionloc-bodyct.md`](docs/lesionloc-bodyct.md) gives the counts to expect, and the results of the paper's models to compare with.

The [benchmark documentation](docs/benchmark.md) gives the submission formats and the metrics. The [LesionCompass documentation](docs/lesioncompass.md) says how the dataset was built, how to rebuild it, and how to apply the method to another dataset.

## License

The code is under the CC BY-NC 4.0 license, for non-commercial use ([LICENSE](LICENSE)). The released data are LIDC-IDRI's: its CTs keep the license of their source, CC BY 3.0, and are used under [TCIA's Data Usage Policy](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/); the rest (prompts, questions, answers, masks and lesion attributes) is under CC BY-NC 4.0. An AbdomenAtlas 3.0 part built from its release falls entirely under its license, CC BY-NC-SA 4.0, for non-commercial use. The [Citation](#citation) section lists the references to cite.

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

LesionLoc-BodyCT is built from LIDC-IDRI and AbdomenAtlas 3.0, and its regions come from TotalSegmentator: cite them too, as their authors ask. LIDC-IDRI asks for its data, its paper and The Cancer Imaging Archive; AbdomenAtlas 3.0 for RadGPT; TotalSegmentator for its paper and, for the Couinaud segments, the paper its README names.

```bibtex
@misc{armato2015lidcdata,
  title        = {Data From {LIDC-IDRI}},
  author       = {Armato III, Samuel G. and McLennan, Geoffrey and Bidaut, Luc and McNitt-Gray, Michael F. and
                  Meyer, Charles R. and Reeves, Anthony P. and Zhao, Binsheng and Aberle, Denise R. and
                  Henschke, Claudia I. and Hoffman, Eric A. and Kazerooni, Ella A. and MacMahon, Heber and
                  van Beek, Edwin J. R. and Yankelevitz, David and Biancardi, Alberto M. and Bland, Peyton H. and
                  Brown, Matthew S. and Engelmann, Roger M. and Laderach, Gary E. and Max, Daniel and
                  Pais, Richard C. and Qing, David P.-Y. and Roberts, Rachael Y. and Smith, Amanda R. and
                  Starkey, Adam and Batra, Poonam and Caligiuri, Philip and Farooqi, Ali and Gladish, Gregory W. and
                  Jude, C. Matilda and Munden, Reginald F. and Petkovska, Iva and Quint, Leslie E. and
                  Schwartz, Lawrence H. and Sundaram, Baskaran and Dodd, Lori E. and Fenimore, Charles and Gur, David and
                  Petrick, Nicholas and Freymann, John and Kirby, Justin and Hughes, Brian and
                  Vande Casteele, Alessi and Gupte, Sangeeta and Sallam, Maha and Heath, Michael D. and
                  Kuhn, Michael H. and Dharaiya, Ekta and Burns, Richard and Fryd, David S. and
                  Salganicoff, Marcos and Anand, Vikram and Shreter, Uri and Vastagh, Stephen and Croft, Barbara Y. and
                  Clarke, Laurence P.},
  howpublished = {The Cancer Imaging Archive},
  year         = {2015},
  doi          = {10.7937/K9/TCIA.2015.LO9QL9SX}
}

@article{armato2011lidc,
  title   = {The Lung Image Database Consortium ({LIDC}) and Image Database Resource Initiative ({IDRI}): A Completed
             Reference Database of Lung Nodules on {CT} Scans},
  author  = {Armato III, Samuel G. and others},
  journal = {Medical Physics},
  volume  = {38},
  number  = {2},
  pages   = {915--931},
  year    = {2011},
  doi     = {10.1118/1.3528204}
}

@article{clark2013tcia,
  title   = {The Cancer Imaging Archive ({TCIA}): Maintaining and Operating a Public Information Repository},
  author  = {Clark, Kenneth and others},
  journal = {Journal of Digital Imaging},
  volume  = {26},
  number  = {6},
  pages   = {1045--1057},
  year    = {2013},
  doi     = {10.1007/s10278-013-9622-7}
}

@article{bassi2025radgpt,
  title   = {RadGPT: Constructing 3D Image-Text Tumor Datasets},
  author  = {Bassi, Pedro RAS and Yavuz, Mehmet Can and Wang, Kang and Chen, Xiaoxi and Li, Wenxuan and
             Decherchi, Sergio and Cavalli, Andrea and Yang, Yang and Yuille, Alan and Zhou, Zongwei},
  journal = {arXiv preprint arXiv:2501.04678},
  year    = {2025},
  url     = {https://github.com/MrGiovanni/RadGPT}
}

@article{wasserthal2023totalsegmentator,
  title   = {{TotalSegmentator}: Robust Segmentation of 104 Anatomic Structures in {CT} Images},
  author  = {Wasserthal, Jakob and Breit, Hanns-Christian and Meyer, Manfred T. and Pradella, Maurice and
             Hinck, Daniel and Sauter, Alexander W. and Heye, Tobias and Boll, Daniel T. and Cyriac, Joshy and
             Yang, Shan and Bach, Michael and Segeroth, Martin},
  journal = {Radiology: Artificial Intelligence},
  volume  = {5},
  number  = {5},
  pages   = {e230024},
  year    = {2023},
  doi     = {10.1148/ryai.230024}
}

@inproceedings{tian2019couinaud,
  title     = {Automatic Couinaud Segmentation from {CT} Volumes on Liver Using {GLC-UNet}},
  author    = {Tian, Jiang and Liu, Li and Shi, Zhongchao and Xu, Feiyu},
  booktitle = {Machine Learning in Medical Imaging (MLMI 2019)},
  series    = {Lecture Notes in Computer Science},
  pages     = {274--282},
  publisher = {Springer},
  year      = {2019},
  doi       = {10.1007/978-3-030-32692-0_32}
}
```
