"""Command line: `lesionloc-bodyct vqa ...` and `lesionloc-bodyct seg ...`."""

import argparse
import sys
from pathlib import Path

from lesioncompass.benchmark.data import SPLITS, SUBSETS, DataError, read_manifests


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lesionloc-bodyct", description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    for task, pred_help in (
        ("vqa", "a .jsonl file of {'id', 'answer'} lines, or a .zip of such files"),
        ("seg", "a directory or a .zip holding <dataset>/<scan_id>/<prompt_id>.nii.gz"),
    ):
        sub = tasks.add_parser(task, help=f"score a {task} submission")
        sub.add_argument("--data-dir", type=Path, required=True, help="the data directory (DATA_FORMAT.md)")
        sub.add_argument("--pred", type=Path, required=True, help=pred_help)
        sub.add_argument("--out", type=Path, required=True, help="where to write the metrics")
        sub.add_argument("--split", choices=SPLITS, default="test", help="the split to score (default: test)")
        sub.add_argument("--subset", choices=SUBSETS, default="full", help="the whole split or its short subset")
        sub.add_argument("--datasets", nargs="+", help="score only these datasets (default: all)")
        if task == "seg":
            sub.add_argument("--workers", type=int, default=1, help="scans scored in parallel")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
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


if __name__ == "__main__":
    sys.exit(main())
