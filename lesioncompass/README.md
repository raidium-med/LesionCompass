# LesionCompass

LesionCompass turns a lesion segmentation dataset into text prompts and questions that designate lesions by where they
lie. It places each lesion in its organ's regions (lobes, Couinaud segments, kidneys), measures its size and its
position, and from these attributes writes:

- **segmentation prompts**, each with its mask: "nodule in the right upper lobe", "lesions in both kidneys", "lesion in
  the liver segment VI measuring 12 mm", "lesion in the anterior part of the right upper lobe";
- **questions** with their answers: yes / no, multiple choice and open, about presence, counts, sides, regions, sizes
  and positions.

Each prompt designates exactly its target lesions, so a model ignoring the stated location is penalized. This package
holds the method, the converters of LIDC-IDRI and AbdomenAtlas 3.0, and the build of LesionLoc-BodyCT, the dataset made
from them. The paper describes the method (Sec. 3 and App. A); the scorer of the benchmark is in
[`../benchmark/`](../benchmark/).

## Install

```bash
cd lesioncompass
uv sync                  # the method, and the AbdomenAtlas converter
uv sync --extra anatomy  # + TotalSegmentator, to segment the anatomy yourself (GPU)
uv sync --extra lidc     # + the LIDC-IDRI converter's dependencies
```

Python 3.11 or 3.12.

## Rebuild LesionLoc-BodyCT

Per dataset: convert the public release to the source format, segment the regions the lesions are placed in, build.

**1. Download the releases.**

- LIDC-IDRI, from [TCIA](https://www.cancerimagingarchive.net/collection/lidc-idri/) (DOI 10.7937/K9/TCIA.2015.LO9QL9SX):
  the CT series (the `LIDC-IDRI/` folder) and their `metadata.csv`. pylidc holds the readers' annotations.
- AbdomenAtlas 3.0, from [Hugging Face](https://huggingface.co/datasets/AbdomenAtlas/AbdomenAtlas3.0Mini), revision
  `f94cd3f4b9aa046e681f00b21a880af39c511146`: the `BDMAP_*` cases, extracted, and `TrainTestIDS/`.

**2. Convert them** to the source format (`src/lesioncompass/source.py`):

```bash
uv run lesioncompass convert lidc-idri --raw <TCIA download> --out sources
uv run lesioncompass convert abdomenatlas --raw <cases> --splits-dir <TrainTestIDS> --out sources
```

They write `sources/LIDC-IDRI/` and `sources/AbdomenAtlas-3.0/`: a source folder's name is its dataset's, which picks
its settings (`configs/<name>.yaml`). The LIDC-IDRI split ships with the package (`convert/data/lidc_idri_split.csv`).
The AbdomenAtlas split is drawn from the release's IID split, then `convert/data/abdomenatlas_decisions.csv` drops each
train or val scan whose patient has a scan in a later split, each extra copy of a CT, and the train and val scans with
faulty lesion masks, and gives each scan kept the union of its copies' lesion masks. Each row names a scan, its action,
the scans linked to it and the reason; App. B.1 of the paper describes the audit that wrote the file.

**3. Segment the anatomy**, or download the masks the paper's dataset was built with:

```bash
uv run --extra anatomy lesioncompass anatomy --source sources/LIDC-IDRI --anatomy anatomy/LIDC-IDRI --gpus 0 1
```

TotalSegmentator 2.12 segments, per scan, only the regions its lesion classes need: the five lung lobes, the two
kidneys, the eight Couinaud segments. Its GPU inference is not seeded, so a new run may differ from the paper's masks by
a few voxels, and a lesion at a region's border may then be placed otherwise. To rebuild the paper's dataset exactly,
use the paper's anatomy masks.

> To be confirmed: where the anatomy masks are published, and under which license.

**4. Build:**

```bash
uv run lesioncompass build --source sources/LIDC-IDRI --anatomy anatomy/LIDC-IDRI --out data --workers 12
```

`build` places each lesion in its region and measures it (`lesions/`), then writes the prompts with their masks
(`seg/`) and the questions (`vqa/`). `data/LIDC-IDRI/` then holds the dataset in the release format of the benchmark
([`DATA_FORMAT.md`](../benchmark/DATA_FORMAT.md)), every split side by side, and the lesion attributes:

```
manifest.json                            # counts per split, SHA-256 of every file
images/<scan_id>.nii.gz                  # the CT, closest-canonical RAS, without its header's free text
seg/prompts.jsonl                        # one prompt per line: text, category, wording, organ, lesion ids, split, short
seg/masks/<scan_id>/<prompt_id>.nii.gz   # the union of the prompt's lesions
lesions/attributes.jsonl                 # one lesion per line: its attributes (below)
lesions/masks/<scan_id>.nii.gz           # every lesion of the scan, under its id
vqa/questions.jsonl  vqa/answers.jsonl   # the questions, and their answers
```

A scan's lesion ids are the same in every file: `lesion_ids` in a prompt, the values of `lesions/masks`, `lesion_id` in
`attributes.jsonl`. The build takes about 10 s per scan and process.

To write one task only, run `lesioncompass prompts` (`seg/`) or `lesioncompass vqa` (`vqa/`), with the same arguments.
Both first place the lesions (`images/`, `lesions/`), unless a command already did it in the same `--out`, then write
their own files and the manifest; a later `build` adds what is missing. The lesions are kept in
`data/.lesioncompass/LIDC-IDRI/` and reused only with the same source, anatomy, settings, `--version` and
`--link-images`; otherwise the command stops and asks for a new directory. Two commands may run at once: the second
waits for the lesions of the first.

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

The cascade (Sec. 3.1 of the paper) names a lesion after the region holding at least half of it (`single`),
with a second region of the same organ holding 35 % of it (`merged`); else after the two regions of one organ holding
half of it together (`merged`); else after a region holding 30 % of it, 10 % in the lung (`relaxed`); else after the
regions it abuts, by the first two rules on its 5 mm shell (`shell-single`, `shell-merged`). A liver lesion over three
regions or more, each holding 10 % of it, is `spread`: it is named after the smallest hepatic lobe or section, or the
liver, holding 90 % of its part in the liver.

`geometry` holds, in the lung and the liver: `surface_mm`, the distance from the lesion to the organ's surface;
`depth_rel`, the depth of its centre, 0 at the surface and 1 at the deepest point of its part of the organ;
`below_top_mm`, from the top of the organ down to its centre; for a lesion in one region, its centre's quantile (`q_*`)
and offset (`offset_*_mm`) along each patient axis.

## Apply it to another dataset

Write the dataset in the source format (`src/lesioncompass/source.py`): a folder named after the dataset, holding
`scans.csv` (`scan_id`, `split`) and one folder per scan with its CT (`ct.nii.gz`, closest-canonical RAS) and a mask per
non-empty label (`<label>.nii.gz`), binary or, with `keep_source_instances` in the overlay, one value per lesion. Name
the lesion classes after their organ (`lesion_liver`, `lesion_lung`, `lesion_kidney`), or map them in an overlay,
`src/lesioncompass/configs/<dataset name>.yaml`, as the two given ones do; a scan's lesions are numbered class after
class, in the overlay's `lesion_classes` order, then alphabetically. List in `configs/vqa.yaml` the organs whose
lesions are all annotated (`scope`): only there may a question assert an absence or a count. The thresholds were set on
LIDC-IDRI and AbdomenAtlas 3.0 and may need adapting to other datasets (App. A.1 of the paper).

## Known deviation

The LIDC-IDRI converter writes each nodule as its whole bounding box, so the box of a later nodule erases the part of
an earlier one lying in it. It is kept, so that the converter gives the paper's dataset: six nodules lose voxels, three
of them most of their voxels, all in the training split; one test nodule loses a single voxel.

## License and data

The code is under the Apache 2.0 license. The data the method writes derive from their sources and follow their
licenses: AbdomenAtlas 3.0 under CC BY-NC-SA 4.0, LIDC-IDRI under CC BY 3.0 (cite its data and paper as TCIA asks).

> To be checked before release: the code's license, the data licenses and citations against their sources, and the
> license of TotalSegmentator's weights for the masks it produces.

## Citation

To come.
