"""Launch finite seed pairs without repeating completed DDQN runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import time

from prompt_pair import ARMS, BASE, CACHE, ROOT, SEEDS, digest, ensure, load_group, read


def execute(task):
    arm, seed, total, cap, stop = task
    label = "train" if not cap else f"matched_{cap}"
    path = BASE / label / f"{arm}_{seed}" / f"b{total}"
    progress = path / "progress.json"
    dest = min(stop or total, total)
    log = CACHE / f"{label}_{arm}_{seed}_{total}.log"
    if progress.exists():
        meta = read(progress)
        if meta["completed"] >= dest and (meta["status"] == "complete" or dest < total):
            if meta["status"] == "complete":
                ensure(meta["curve_sha256"] == digest(path / "curve.csv")
                       and meta["model_sha256"] == digest(path / f"models/b{total}.d3")
                       and meta["checkpoint_sha256"] == digest(path / "checkpoint.pkl"),
                       "bad completed result")
            print("SKIP", arm, seed, meta["completed"], flush=True)
            return
    argv = [sys.executable, "-B", "-u", "train_prompt_pair.py", arm, str(seed),
            "--total", str(total), "--limit", str(cap)]
    if stop:
        argv.extend(["--stop", str(stop)])
    print("START", arm, seed, dest, flush=True)
    start = time.monotonic()
    with log.open("ab") as output:
        child = subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT, cwd=ROOT,
                               creationflags=(subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0))
    ensure(child.returncode == 0, f"training failed, inspect {log}")
    rec = read(progress)
    ensure(rec["completed"] == dest and rec["status"] == ("complete" if dest == total else "paused"),
           "wrong stop or incomplete")
    print("DONE", arm, seed, dest, "seconds", round(time.monotonic()-start, 1), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--total", type=int, default=290, choices=(290, 1000))
    cli.add_argument("--workers", type=int, default=2, choices=(1,2,3,4,5))
    cli.add_argument("--first", type=int, default=5, choices=range(1,6))
    cli.add_argument("--stop", type=int)
    cli.add_argument("--matched", action="store_true")
    opts = cli.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    counts = {a: len(load_group(a, 0)["actions"]) for a in ARMS}
    cap = min(counts.values()) if opts.matched else 0
    chosen = [a for a in ARMS if counts[a] > cap]
    ensure(chosen, "both arms already have the same transition count")
    jobs = [(a, seed, opts.total, cap, opts.stop)
            for i, seed in enumerate(SEEDS[:opts.first])
            for a in (chosen if not i % 2 else chosen[::-1])]
    with ThreadPoolExecutor(max_workers=opts.workers) as pool:
        list(pool.map(execute, jobs))


if __name__ == "__main__":
    main()
