"""Bounded batches that skip existing full runs and resume saved partial jobs.

First run launch_step5.py long and windows (three workers each). After windows
run queue_step5_controls.py short. When short is complete, lane a fits into
its three slots. After long completes, lane b uses its three slots.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

from launch_step5 import FIRST, LOG, ROOT, execute, jobs
from queue_step5_controls import make_jobs
from run_step6_matrix import JOBS, cell_dir, tag


def matrix():
    for item in JOBS:
        yield ROOT / "run_step6_matrix.py", (tag(*item),), cell_dir(item,5)


def lane(which):
    if which == "a":
        return [*make_jobs("interval"), *make_jobs("frozen")]
    if which == "b":
        return [*jobs("later"), *make_jobs("tune"), *matrix()]
    if which == "extra":
        return list(make_jobs("extra"))
    if which == "matrix":
        return list(matrix())
    raise ValueError(which)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("which", choices=["a","b","matrix","extra"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    LOG.mkdir(parents=True, exist_ok=True)
    batch = lane(args.which)[args.offset:][:args.limit]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(execute, batch))
