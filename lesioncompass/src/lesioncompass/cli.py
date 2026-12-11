"""Convert a public release to the source format, segment its anatomy, build the dataset."""

import argparse
import logging
from pathlib import Path


def _convert(args: argparse.Namespace) -> None:
    if args.dataset == "lidc-idri":
        from lesioncompass.convert.lidc_idri import convert

        convert(args.raw, args.out, args.workers)
    else:
        from lesioncompass.convert.abdomenatlas import convert

        convert(args.raw, args.out, args.workers, args.splits_dir)


def _anatomy(args: argparse.Namespace) -> None:
    from lesioncompass.anatomy import run_anatomy
    from lesioncompass.config import load_config
    from lesioncompass.source import dataset_name

    run_anatomy(args.source, args.anatomy, load_config(dataset_name(args.source)), args.gpus)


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
    convert.add_argument("--workers", type=int, default=8, help="the number of processes")
    convert.add_argument("--splits-dir", type=Path, default=None, help="AbdomenAtlas: default <raw>/TrainTestIDS")
    convert.set_defaults(run=_convert)

    anatomy = commands.add_parser("anatomy", help="segment the regions the lesions are placed in (GPU)")
    anatomy.add_argument("--source", type=Path, required=True, help="the source folder, named after its dataset")
    anatomy.add_argument("--anatomy", type=Path, required=True, help="the anatomy directory to fill")
    anatomy.add_argument("--gpus", type=int, nargs="+", default=[0], help="the GPUs the scans are shared among")
    anatomy.set_defaults(run=_anatomy)

    dataset = argparse.ArgumentParser(add_help=False)
    dataset.add_argument("--source", type=Path, required=True, help="the source folder, named after its dataset")
    dataset.add_argument("--anatomy", type=Path, required=True, help="the anatomy directory of the source")
    dataset.add_argument("--out", type=Path, required=True, help="the data directory: <out>/<dataset name>")
    dataset.add_argument("--version", default="1.0.0", help="the dataset version recorded in its manifest")
    dataset.add_argument("--workers", type=int, default=8, help="the number of processes")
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
