"""The order-preserving parallel map the converters and the build run their scans through."""

import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any, TypeVar

from tqdm import tqdm

T = TypeVar("T")


def parallel_map(function: Callable[..., T], *items_lists: list[Any], workers: int, desc: str) -> list[T]:
    """``function`` over the items as ``map`` takes them, in ``workers`` spawned processes; the results in order."""
    total = len(items_lists[0])
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            return list(tqdm(executor.map(function, *items_lists, chunksize=1), total=total, desc=desc))
    return [function(*items) for items in tqdm(zip(*items_lists), total=total, desc=desc)]
