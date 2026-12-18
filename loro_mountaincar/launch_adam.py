"""Run the registered optimizer-only pairs once. Completed trials are verified and skipped."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import sys
import time

from improvement_data import ROOT, WORK
from prompt_pair import digest, ensure, read, save
from reset_adam import cases, paths, reference, validate

LOGS = WORK / "optimizer"


def one(arm, seed):
    *_, dest = paths(arm, seed)
    flag = dest / "progress.json"
    if flag.exists() and read(flag)["status"] == "complete":
        validate(arm, seed)
        print("REUSE", arm, seed, flush=True)
        return
    start = time.monotonic()
    path = LOGS / f"{arm}_{seed}.log"
    for attempt in range(2):
        print("START", arm, seed, attempt+1, flush=True)
        with path.open("ab") as log:
            before = log.tell()
            p = subprocess.run([sys.executable, "-B", "-X", "faulthandler", "-u", "reset_adam.py",
                                arm, str(seed)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if p.returncode == 0:
            break
        progress = read(flag) if flag.exists() else {}
        issue = dict(arm=arm, seed=seed, code=p.returncode, attempt=attempt+1,
                     progress=progress, log_size=path.stat().st_size, log_sha=digest(path))
        save(LOGS / f"{arm}_{seed}_{time.time_ns()}_exit.json", issue)
        print("EXIT", arm, seed, p.returncode, progress.get("completed"), flush=True)
        # Only attempt checkpoint recovery for native exits, never ignore a Python guard.
        ensure(attempt == 0 and b"Traceback (most recent" not in path.read_bytes()[before:],
               f"worker error, see {path}")
    values = validate(arm, seed)
    print("DONE", arm, seed, round(sum(values)/len(values), 4),
          round(time.monotonic()-start, 2), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2, choices=(1,2,3))
    cli.add_argument("--batch", choices=("all","first","matched","confirm"), default="all")
    args = cli.parse_args()
    todo = [(a,s) for b,a,s in cases() if args.batch in ("all",b)]
    ensure(len(todo)==len(set(todo))==len({paths(a,s)[2] for a,s in todo}), "duplicate job")
    LOGS.mkdir(parents=True, exist_ok=True)
    for a,s in todo:
        reference(a,s)
    print("CHECKED", len(todo), "reference pairs", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(one,a,s) for a,s in todo]
        try:
            for job in as_completed(jobs):
                job.result()
        except BaseException:
            for job in jobs:
                job.cancel()
            raise


if __name__ == "__main__":
    main()
