# LesionCompass

LesionCompass turns a lesion segmentation dataset into text prompts and questions that designate lesions by where they lie. It places each lesion in its organ's regions (lobes, Couinaud segments, kidneys), measures its size and its position, and from these attributes writes:

- **segmentation prompts**, each with its mask: "nodule in the right upper lobe", "lesions in both kidneys", "lesion in the liver segment VI measuring 12 mm", "lesion in the anterior part of the right upper lobe";
- **questions** with their answers: yes / no, multiple choice and open, about presence, counts, sides, regions, sizes and positions.

Each prompt designates exactly its target lesions, so a model ignoring the stated location is penalized. The `lesioncompass` command runs the method, the converters of LIDC-IDRI and AbdomenAtlas 3.0, and the build of LesionLoc-BodyCT, the dataset made from them. [The paper](https://arxiv.org/abs/2612.18862) describes the method (Sec. 3 and App. A); the same command scores a model on the LesionCompass Benchmark, `lesioncompass benchmark` ([`benchmark.md`](benchmark.md)).

## Install

```bash
git clone https://github.com/raidium-med/LesionCompass && cd LesionCompass
uv sync --all-extras  # the method and the benchmark; a plain uv sync installs the benchmark only
```

Python 3.11 or later; the release was built with Python 3.12. A plain `uv sync` is enough for the benchmark; the method also needs two extras, which `--all-extras` installs: `anatomy`, TotalSegmentator, to segment the anatomy (about 3 GB with PyTorch and CUDA), and `lidc`, pylidc and dcm2niix, for the LIDC-IDRI converter (`uv sync --extra anatomy` leaves it out). The commands below run from the repository root with `uv run`, which keeps what the sync installed; a later `uv sync` without the extras removes them.

## Rebuild LesionLoc-BodyCT

LesionLoc-BodyCT's LIDC-IDRI part is released as built, on Hugging Face ([raidium/LesionLoc-BodyCT](https://huggingface.co/datasets/raidium/LesionLoc-BodyCT)), scored by the LesionCompass Benchmark ([`benchmark.md`](benchmark.md)). Its AbdomenAtlas 3.0 part is not released for now, for licensing reasons: the steps below are how to build it, as well as how to rebuild LIDC-IDRI's. They also show the method end to end on two datasets, an example to follow on others ([Apply it to another dataset](#apply-it-to-another-dataset)).

Per dataset: convert the public release to the source format, segment the regions the lesions are placed in, build.

**1. Download the releases.**

- LIDC-IDRI, from [TCIA](https://www.cancerimagingarchive.net/collection/lidc-idri/) (DOI 10.7937/K9/TCIA.2015.LO9QL9SX): the CT series (the `LIDC-IDRI/` folder) and their `metadata.csv`. pylidc holds the readers' annotations.
- AbdomenAtlas 3.0, from [Hugging Face](https://huggingface.co/datasets/AbdomenAtlas/AbdomenAtlas3.0Mini): `TrainTestIDS/`, and the tarballs of `image_only/` and `mask_only/`, both extracted into the same `BDMAP_*` folders (each with its `ct.nii.gz` and `segmentations/`). The paper's dataset was built from revision `f94cd3f4b9aa046e681f00b21a880af39c511146`. On 10 December 2026, AbdomenAtlas 3.0 replaced it with a revision that no longer distributes the CTs it maps to RSNA 2023 Abdominal Trauma Detection (`TrainTestIDS/IDMappings.csv`) and keeps every other CT and mask unchanged. The converter skips the cases without a CT, so a build lacks the 327 scans made from them (251 train, 43 val and 33 test scans). Its other scans get the paper's prompts, masks and lesion attributes, up to TotalSegmentator's variation (step 3); its questions, prior and short subsets are drawn anew over the splits as they stand, so they differ in part from the paper's.

**2. Convert them** to the source format (`src/lesioncompass/source.py`):

```bash
uv run lesioncompass convert lidc-idri --raw <TCIA download> --out sources
uv run lesioncompass convert abdomenatlas --raw <cases> --splits-dir <TrainTestIDS> --out sources
```

They write `sources/LIDC-IDRI/` and `sources/AbdomenAtlas-3.0/`: a source folder's name is its dataset's, which picks its overlay (`src/lesioncompass/configs/<name>.yaml`). The LIDC-IDRI split ships with the package (`src/lesioncompass/convert/data/lidc_idri_split.csv`). The AbdomenAtlas split is drawn from the release's IID split, then edited by `src/lesioncompass/convert/data/abdomenatlas_decisions.csv`, one row per scan with its action, the scans linked to it and the reason. It drops the 283 train and val scans linked to a scan of a later split (159 copies of its CT, the others likely of the same patient), the 265 extra copies of a CT within train or val, and the 25 train and val scans whose lesion masks of two organs overlap or whose lesion lies outside its organ; the 419 scans kept with copies take the union of their copies' lesion masks. Three pairs of copies stay in test, both scans of each. App. B.1 of the paper says how the links were found.

**3. Segment the anatomy:**

```bash
uv run lesioncompass anatomy --source sources/AbdomenAtlas-3.0 --anatomy anatomy/AbdomenAtlas-3.0 --gpus 0 1
```

TotalSegmentator 2.12 segments, per scan, only the regions its lesion classes need: the five lung lobes, the two kidneys, the eight Couinaud segments. It needs an NVIDIA GPU, downloads TotalSegmentator's weights on its first run, and skips the scans already segmented, so that a stopped run resumes. It took about 20 s per scan on an NVIDIA RTX 4090 (measured on three scans): about 19 hours on one GPU for the 3,124 AbdomenAtlas 3.0 scans with a lesion, half that with `--gpus 0 1`. A new run may differ from the paper's masks by a few voxels, depending on the GPU, the library versions and the GPU's load; on 12 test scans, a rerun with TotalSegmentator 2.12.0, nnU-Net 2.8.1 and PyTorch 2.15 on an NVIDIA RTX 4090 changed no prompt. The LIDC-IDRI masks the paper's dataset was built with come with its download (`data/anatomy/LIDC-IDRI/` after the Quick start of the README): pass them as `--anatomy` to rebuild LIDC-IDRI's part exactly, with `--out` a directory other than the download's, since the build stops on a dataset directory it did not write.

**4. Build:**

```bash
uv run lesioncompass build --source sources/AbdomenAtlas-3.0 --anatomy anatomy/AbdomenAtlas-3.0 --out data --workers 12
```

`build` places each lesion in its region and measures it (`lesions/`), then writes the prompts with their masks (`seg/`) and the questions (`vqa/`). `data/AbdomenAtlas-3.0/` then holds the dataset, every split side by side, in the release format of the benchmark, whose files [`DATA_FORMAT.md`](DATA_FORMAT.md) lists. The images keep the CT's voxels and affine, without its header's free text. With 12 processes each, the builds of the paper's LIDC-IDRI and AbdomenAtlas 3.0 parts took about 5.5 hours each, running at once on 32 CPUs. One process can take up to about 50 GB of RAM on the largest AbdomenAtlas 3.0 scans: lower `--workers` if memory runs short. The output takes about 75 GB for LIDC-IDRI and 165 GB for AbdomenAtlas 3.0, mostly the CTs, and `sources/` about as much again. `lesioncompass benchmark stats --data-dir data` then counts what the build wrote, to compare with the counts of [`lesionloc-bodyct.md`](lesionloc-bodyct.md).

To write one task only, run `lesioncompass build seg` (`seg/`) or `lesioncompass build vqa` (`vqa/`), with the same arguments. Both first place the lesions (`images/`, `lesions/`), unless a command already did it in the same `--out`, then write their own files and the manifest; a later `build` adds what is missing. The lesions are kept in `data/.lesioncompass/AbdomenAtlas-3.0/` and reused only with the same source and anatomy (their folders, each scan's labels and segmented regions; not their voxels), settings, package version, `--version` and `--link-images`. Otherwise, or after an interrupted lesion step, the command stops: delete `data/AbdomenAtlas-3.0/` or build into a new directory. Commands may run at once in one directory: they take turns, one step at a time.

`--link-images` links `images/` to the source's CTs instead of writing them, which saves the disk of a second copy. Their headers then stay as the source wrote them, free text included (the patient's age, sex or exam dates, in some sources): do not share such a build.

### Lesion attributes

`lesions/attributes.jsonl` holds one line per lesion of a scan with a prompt, placed or not:

| Field | Meaning |
|---|---|
| `lesion_id`, `scan_id`, `split` | Which lesion |
| `source_label`, `organ` | The source's class, and the organ the lesion is counted in |
| `outcome` | How the cascade placed it (below): `single`, `merged`, `relaxed`, `shell-single`, `shell-merged`, `spread`; `annotated` when the source names its organ; `dropped` when nothing placed it |
| `assigned_regions` | The regions naming it, at most two; for a `spread` lesion, those of its grouping |
| `withheld` | Placed, but in no prompt: a dropped lesion near its place leaves every prompt of that place ambiguous |
| `longest_axis_mm`, `bbox_size_mm`, `volume_mm3`, `n_voxels` | Its size; the longest side of its bounding box is the size the prompts and questions use |
| `bbox_voxel`, `centroid_voxel`, `centroid_mm` | Where it lies on the image's grid |
| `overlaps`, `overlap_total` | The share of the lesion in each candidate region |
| `n_fragments_attached` | The annotation specks joined to it |
| `geometry` | Its depth and position measurements, in the lung and the liver (below) |
| `relative_words` | The word each measurement earns: a word, `""` when the lesion clearly has none, `null` when it lies in the band around a threshold |
| `organ_distance_mm`, `side_to_distance_mm` | For a dropped lesion: how far it lies from its organ, and from each side |

The cascade (Sec. 3.1 of the paper) names a lesion after the region holding at least half of it (`single`), with a second region of the same organ holding 35 % of it (`merged`); else after the two regions of one organ holding half of it together (`merged`); else after a region holding 30 % of it, 10 % in the lung (`relaxed`); else after the regions it abuts, by the first two rules on its 5 mm shell, where the top region pairs only with the next region of its organ and no relaxed tier follows (`shell-single`, `shell-merged`). A liver lesion over three regions or more, each holding 10 % of it, is `spread`: it is named after the smallest hepatic lobe or section, or the liver, holding 90 % of its part in the liver.

`geometry` holds, in the lung and the liver: `surface_mm`, the distance from the lesion to the organ's surface; `depth_rel`, the depth of its center, 0 at the surface and 1 at the deepest point of its part of the organ; `below_top_mm`, from the top of the organ down to its center; for a lesion in one region, its center's quantile (`q_*`) and offset (`offset_*_mm`) along each patient axis.

## Apply it to another dataset

Work in a clone ([Install](#install)): a dataset's settings are files of the package, its overlay `src/lesioncompass/configs/<name>.yaml` and its entry in `src/lesioncompass/configs/vqa.yaml`. Write the dataset in the source format (`src/lesioncompass/source.py`), then segment its anatomy and build it (steps 3 and 4 above). The two converters (`src/lesioncompass/convert/`) and their overlays are worked examples of both kinds of sources: one lesion class whose mask indexes its lesions (LIDC-IDRI); four classes of binary masks, two of them in organs without regions (AbdomenAtlas 3.0).

```text
<name>/                     # the dataset's name, which picks its overlay: src/lesioncompass/configs/<name>.yaml
  scans.csv                 # scan_id,split; split is train, val or test, other rows are ignored
  <scan_id>/ct.nii.gz       # the CT in Hounsfield units, closest-canonical RAS
  <scan_id>/<label>.nii.gz  # one mask per non-empty label, on the CT's grid (same shape and affine)
```

- The CT and its masks must already be in the closest canonical RAS orientation (`nibabel.as_closest_canonical`, as `src/lesioncompass/convert/common.py` does): the build neither reorients nor checks them.
- A label is a lesion class when its name contains `lesion`, `tumor`, `nodule`, `mass` or `metasta`, in any case (`split_label_patterns`), and `skip_labels` does not name it. The build reads no other label, except those `vqa.yaml` lists in `source_structures`. A lesion mask is binary, and the build splits it into lesions, or holds one value per lesion (`keep_source_instances: true` in the overlay).
- A lesion class named `lesion_lung`, `lesion_liver` or `lesion_kidney`, or mapped to one of them in the overlay (`label_aliases`), is placed among that organ's regions: the lobes, the Couinaud segments or the kidneys. A class mapped to a localization (`label_localizations`) is placed as that localization says: the pancreas and the colon have no region, so their lesions are named after the organ; a new organ is declared in `localizations` of `src/lesioncompass/configs/lesioncompass.yaml`, as the pancreas and the colon are. Any other class is placed among all these regions, with the generic profile's wording: one prompt per lesion group naming its regions, without the sizes, positions, organ-wide prompts and sides the organ profiles add (`src/lesioncompass/profiles.py`).
- A scan's lesions are numbered class after class, in the overlay's `lesion_classes` order, then alphabetically.
- `src/lesioncompass/configs/vqa.yaml` must list the dataset in `scope`, with the organs whose lesions are all annotated: only there may a question assert an absence or a count. An organ gets questions only with an entry in `organs` (its names and adjective).

For example, a dataset `MyLiverTumors` whose scans each hold one binary mask of liver tumors, `tumor.nii.gz`, needs an overlay that places them among the Couinaud segments:

```yaml
# src/lesioncompass/configs/MyLiverTumors.yaml
lesion_classes: [tumor]
label_aliases:
  tumor: lesion_liver
```

and, in `src/lesioncompass/configs/vqa.yaml`, the organs whose lesions it annotates in full:

```yaml
scope:
  MyLiverTumors: [liver]
```

`lesioncompass anatomy` then runs TotalSegmentator's `liver_segments` task only on its scans, and `lesioncompass build` writes `data/MyLiverTumors/`.

The thresholds were set on LIDC-IDRI and AbdomenAtlas 3.0 and may need adapting to other datasets (App. A.1 of the paper).

## License and data

The code is under the CC BY-NC 4.0 license, for non-commercial use ([LICENSE](../LICENSE)). The data the method writes derive from their sources:

- LIDC-IDRI's CTs under CC BY 3.0, its license, used under TCIA's [Data Usage Policy](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/), and the files LesionCompass writes from them (prompts, questions, answers, masks and lesion attributes) under CC BY-NC 4.0: cite its data, its paper and The Cancer Imaging Archive;
- AbdomenAtlas 3.0's under CC BY-NC-SA 4.0, for non-commercial use, data derived from them under the same license: cite RadGPT.

The anatomy masks are under the license of the other files LesionCompass writes from their dataset: CC BY-NC 4.0 for LIDC-IDRI, CC BY-NC-SA 4.0 for AbdomenAtlas 3.0. They come from TotalSegmentator's `total` and `liver_segments` tasks, which TotalSegmentator releases for any use under the Apache 2.0 license: cite TotalSegmentator and, for the Couinaud segments, the paper its README names. The dataset card gives every reference.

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
