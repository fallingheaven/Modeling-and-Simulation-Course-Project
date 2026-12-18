"""Bounded-concurrency dispatcher. Long and window tasks never share output dirs."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / ".runs/step5"
BASE = ROOT / "results/step5_gpu251"
ARMS = ("llm", "random", "policy")
FIRST = 42069


def execute(job):
    script, args, folder = job
    log = LOG / (script.stem + "_" + "_".join(str(x) for x in args) + ".log")
    progress = folder / "progress.json"
    if progress.exists():
        state = json.loads(progress.read_text(encoding="utf-8"))
        if state["status"] == "complete":
            print("SKIP", folder.name, flush=True)
            return
    command = [sys.executable, "-u", str(script), *map(str, args)]
    print("RUN " + " ".join(command[2:]), flush=True)
    with log.open("ab") as f:
        result = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode or json.loads(progress.read_text(encoding="utf-8"))["status"] != "complete":
        raise RuntimeError(f"Failed: {log}")
    print("DONE " + " ".join(command[2:]), flush=True)


def boundary(arm, seed, mode, segment):
    return (ROOT / "run_step5_boundary.py", (arm, seed, mode, "--segment", segment),
            BASE / "boundaries" / f"{arm}_{seed}" / f"r{segment}_{mode}")


def long_run(arm):
    for k in range(2, 6):
        execute(boundary(arm, FIRST, "carry", k))


def jobs(which):
    if which == "windows":
        return [boundary(arm, seed, mode, 2)
                for seed in range(FIRST, FIRST + 5) for mode in ("reset", "carry")
                if seed != FIRST or mode == "reset" for arm in ARMS]
    if which == "later":
        return [boundary(arm, FIRST, "reset", k) for k in range(3, 6) for arm in ARMS]
    raise ValueError(which)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("which", choices=["long", "windows", "later"])
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    LOG.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.which == "long":
            list(pool.map(long_run, ARMS))
        else:
            list(pool.map(execute, jobs(args.which)))
