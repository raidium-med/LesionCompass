"""Convert a public release to the source format, segment its anatomy, build the dataset, score a model on it."""

import argparse
import logging
import sys
from pathlib import Path

from lesioncompass.benchmark.data import SPLITS, SUBSETS, DataError, read_manifests

TASKS = ("seg", "vqa")


def _convert(args: argparse.Namespace) -> int:
    if args.dataset == "lidc-idri":
        from lesioncompass.convert.lidc_idri import convert

        convert(args.raw, args.out, args.workers)
    else:
        from lesioncompass.convert.abdomenatlas import convert

        convert(args.raw, args.out, args.workers, args.splits_dir)
    return 0


def _anatomy(args: argparse.Namespace) -> int:
    from lesioncompass.anatomy import run_anatomy
    from lesioncompass.config import load_config
    from lesioncompass.source import dataset_name

    run_anatomy(args.source, args.anatomy, load_config(dataset_name(args.source)), args.gpus)
    return 0


def _build(args: argparse.Namespace) -> int:
    from lesioncompass.build import build

    steps = (args.task,) if args.task else TASKS
    build(args.source, args.anatomy, args.out, args.version, args.workers, args.link_images, steps)
    return 0


def _benchmark(args: argparse.Namespace) -> int:
    try:
        known_manifests_list = read_manifests(args.data_dir)
        manifests_list = read_manifests(args.data_dir, args.datasets)
        if args.task == "vqa":
            from lesioncompass.benchmark.vqa.report import evaluate, write_report

            result, scored_list = evaluate(manifests_list, known_manifests_list, args.pred, args.split, args.subset)
            write_report(result, scored_list, args.out)
        else:
            from lesioncompass.benchmark.seg.report import evaluate, write_report

            result, tables = evaluate(
                manifests_list, known_manifests_list, args.pred, args.split, args.subset, args.workers
            )
            write_report(result, tables, args.out)
    except (DataError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print((args.out / "metrics.md").read_text())
    return 0


def _stats(args: argparse.Namespace) -> int:
    from lesioncompass.benchmark.stats import stats_markdown

    try:
        print(stats_markdown(read_manifests(args.data_dir, args.datasets)))
    except DataError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lesioncompass", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    convert = commands.add_parser(
        "convert",
        help="write the source format from a public release",
        description="Write the source format of LIDC-IDRI or AbdomenAtlas 3.0 from its public release.",
    )
    convert.add_argument("dataset", choices=["lidc-idri", "abdomenatlas"])
    convert.add_argument("--raw", type=Path, required=True, help="the downloaded release")
    convert.add_argument("--out", type=Path, required=True, help="where to write the source, in <out>/<dataset name>")
    convert.add_argument("--workers", type=int, default=8, help="the number of processes (default: %(default)s)")
    convert.add_argument("--splits-dir", type=Path, default=None, help="AbdomenAtlas: default <raw>/TrainTestIDS")
    convert.set_defaults(run=_convert)

    anatomy = commands.add_parser(
        "anatomy",
        help="segment the regions the lesions are placed in (GPU)",
        description="Segment with TotalSegmentator, on the GPU, the regions the lesions of each scan are placed in.",
    )
    anatomy.add_argument("--source", type=Path, required=True, help="the source folder, named after its dataset")
    anatomy.add_argument("--anatomy", type=Path, required=True, help="the anatomy directory to fill")
    anatomy.add_argument(
        "--gpus", type=int, nargs="+", default=[0], help="the GPUs the scans are shared among (default: 0)"
    )
    anatomy.set_defaults(run=_anatomy)

    build = commands.add_parser(
        "build",
        help="write the dataset: lesions, prompts (seg), questions (vqa)",
        description="Write the dataset in the format of the benchmark: the lesions, then the segmentation prompts and "
        "their masks (seg) and the questions and their answers (vqa). A task named writes only its files.",
    )
    build.add_argument("task", nargs="?", choices=TASKS, help="write only this task's files (default: both)")
    build.add_argument("--source", type=Path, required=True, help="the source folder, named after its dataset")
    build.add_argument("--anatomy", type=Path, required=True, help="the anatomy directory of the source")
    build.add_argument("--out", type=Path, required=True, help="the data directory: <out>/<dataset name>")
    build.add_argument(
        "--version", default="1.0.0", help="the dataset version recorded in its manifest (default: %(default)s)"
    )
    build.add_argument("--workers", type=int, default=8, help="the number of processes (default: %(default)s)")
    build.add_argument(
        "--link-images", action="store_true", help="link the images to the source's CTs, headers as they are"
    )
    build.set_defaults(run=_build)

    benchmark = commands.add_parser(
        "benchmark",
        help="score a model's predictions on the benchmark",
        description="Score a model's predictions on the LesionCompass Benchmark.",
    )
    tasks = benchmark.add_subparsers(dest="task", required=True)
    for task, text, pred_help in (
        ("seg", "score segmentation masks", "a directory or a .zip holding <dataset>/<scan_id>/<prompt_id>.nii.gz"),
        ("vqa", "score VQA answers", "a .jsonl file of {'id', 'answer'} lines, or a .zip of such files"),
    ):
        sub = tasks.add_parser(task, help=text, description=f"{text[0].upper()}{text[1:]}.")
        sub.add_argument("--data-dir", type=Path, required=True, help="the data directory (docs/DATA_FORMAT.md)")
        sub.add_argument("--pred", type=Path, required=True, help=pred_help)
        sub.add_argument("--out", type=Path, required=True, help="where to write the metrics")
        sub.add_argument("--split", choices=SPLITS, default="test", help="the split to score (default: test)")
        sub.add_argument(
            "--subset", choices=SUBSETS, default="full", help="the whole split or its short subset (default: full)"
        )
        sub.add_argument("--datasets", nargs="+", help="score only these datasets (default: all)")
        if task == "seg":
            sub.add_argument("--workers", type=int, default=1, help="scans scored in parallel (default: 1)")
        sub.set_defaults(run=_benchmark)
    stats = tasks.add_parser(
        "stats",
        help="count what a data directory holds",
        description="Count what a data directory holds, laid out as the tables of App. B.2 of the paper: scans, "
        "lesions, prompts and questions per split, organ, category and family.",
    )
    stats.add_argument("--data-dir", type=Path, required=True, help="the data directory (docs/DATA_FORMAT.md)")
    stats.add_argument("--datasets", nargs="+", help="count only these datasets (default: all)")
    stats.set_defaults(run=_stats)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
