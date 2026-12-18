"""Dispatch preregistered short runs and target/encoder controls with bounded load."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from launch_step5 import BASE, FIRST, LOG, ROOT, ARMS, execute

SEEDS = range(FIRST, FIRST + 5)
ENCODERS = ("untrained", *ARMS)
FRESH = ("online", "mix", "split", "retain")


def make_jobs(phase):
    if phase in ("short", "extra"):
        arms = [(a, seed) for seed in SEEDS for a in ARMS] if phase == "short" else []
        groups = [FIRST] if phase == "short" else list(SEEDS)[1:]
        arms[3:3] = [(a, seed) for seed in groups for a in FRESH]
        for arm, seed in arms:
            last = "r2_reset" if arm in ARMS else "r5_main"
            yield (ROOT / "run_step5_short.py", (arm, seed),
                   BASE / "short" / f"{arm}_{seed}" / last)
    else:
        if phase == "interval":
            arms = ["online200", "mix200"]
        elif phase == "frozen":
            arms = ["freeze_" + a for a in ENCODERS]
        else:
            arms = ["tune_" + a for a in ARMS]
        for seed in SEEDS:
            for arm in arms:
                yield (ROOT / "run_step5_controls.py", (arm, seed),
                       BASE / "controls" / f"{arm}_{seed}")


def dispatch(job):
    # A pause may have been staged at block 1, the runner resumes it.
    execute(job)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["short", "extra", "interval", "frozen", "tune"])
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    jobs = list(make_jobs(args.phase))[args.offset:][:args.limit]
    LOG.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(dispatch, jobs))
