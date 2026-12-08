"""`lesioncompass`: convert a public release to the source format, segment its anatomy, build the dataset."""

import argparse
import logging
from pathlib import Path

from lesioncompass.source import SPLITS


def _convert(args: argparse.Namespace) -> None:
    if args.dataset == "lidc-idri":
        from lesioncompass.convert.lidc_idri import convert

        convert(args.raw, args.out, args.workers)
    else:
        from lesioncompass.convert.abdomenatlas import convert

        convert(args.raw, args.out, args.workers, args.decisions, args.splits_dir)


def _audit(args: argparse.Namespace) -> None:
    from lesioncompass.convert.abdomenatlas_audit import audit

    audit(args.raw, args.out, args.work_dir, args.workers, args.splits_dir, args.metadata_csv)


def _anatomy(args: argparse.Namespace) -> None:
    from lesioncompass.anatomy import run_anatomy
    from lesioncompass.config import load_config
    from lesioncompass.source import dataset_name

    config = load_config(dataset_name(args.source))
    run_anatomy(args.source, args.anatomy, config, args.splits, args.gpus, args.fast, args.limit)


def _build(args: argparse.Namespace) -> None:
    from lesioncompass.build import build

    build(args.source, args.anatomy, args.out, args.version, args.workers, args.link_images, args.steps)


def main() -> None:
    parser = argparse.ArgumentParser(prog="lesioncompass", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    convert = commands.add_parser("convert", help="write the source format from a public release")
    convert.add_argument("dataset", choices=["lidc-idri", "abdomenatlas"])
    convert.add_argument("--raw", type=Path, required=True, help="the downloaded release")
    convert.add_argument("--out", type=Path, required=True, help="where to write the source, in <out>/<dataset name>")
    convert.add_argument("--workers", type=int, default=8)
    convert.add_argument(
        "--decisions", type=Path, default=None, help="AbdomenAtlas: another decisions CSV than the shipped one"
    )
    convert.add_argument("--splits-dir", type=Path, default=None, help="AbdomenAtlas: default <raw>/TrainTestIDS")
    convert.set_defaults(run=_convert)

    audit = commands.add_parser("audit", help="find the copies of the AbdomenAtlas 3.0 release (hours)")
    audit.add_argument("dataset", choices=["abdomenatlas"])
    audit.add_argument("--raw", type=Path, required=True, help="the downloaded release")
    audit.add_argument("--out", type=Path, required=True, help="the decisions CSV to write")
    audit.add_argument("--work-dir", type=Path, required=True, help="where to keep the intermediate files")
    audit.add_argument("--workers", type=int, default=16)
    audit.add_argument("--splits-dir", type=Path, default=None, help="default <raw>/TrainTestIDS")
    audit.add_argument("--metadata-csv", type=Path, default=None, help="default <raw>/AbdomenAtlas3.0MiniWithMeta.csv")
    audit.set_defaults(run=_audit)

    anatomy = commands.add_parser("anatomy", help="segment the regions the lesions are placed in (GPU)")
    anatomy.add_argument("--source", type=Path, required=True)
    anatomy.add_argument("--anatomy", type=Path, required=True, help="the anatomy directory to fill")
    anatomy.add_argument("--gpus", type=int, nargs="+", default=[0])
    anatomy.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    anatomy.add_argument("--fast", action="store_true", help="TotalSegmentator's 3 mm models (not the paper's)")
    anatomy.add_argument("--limit", type=int, default=None, help="segment at most this many scans")
    anatomy.set_defaults(run=_anatomy)

    dataset = argparse.ArgumentParser(add_help=False)
    dataset.add_argument("--source", type=Path, required=True)
    dataset.add_argument("--anatomy", type=Path, required=True)
    dataset.add_argument("--out", type=Path, required=True, help="the data directory; the dataset goes in <out>/<name>")
    dataset.add_argument("--version", default="1.0.0", help="the dataset version recorded in its manifest")
    dataset.add_argument("--workers", type=int, default=8)
    dataset.add_argument(
        "--link-images", action="store_true", help="link the images to the source's CTs, headers as they are"
    )
    for command, steps, description in (
        ("build", ("prompts", "vqa"), "write the dataset: lesions, prompts, questions"),
        ("prompts", ("prompts",), "write the lesions unless done, then the segmentation prompts and their masks"),
        ("vqa", ("vqa",), "write the lesions unless done, then the questions and their answers"),
    ):
        commands.add_parser(command, parents=[dataset], help=description).set_defaults(run=_build, steps=steps)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.run(args)


if __name__ == "__main__":
    main()
