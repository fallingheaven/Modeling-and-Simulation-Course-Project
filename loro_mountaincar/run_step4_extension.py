"""Run only the missing step 4 jobs. Use the original wsy + gpu_deps environment."""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/step4_gpu251_extension"
LOG = ROOT / ".runs/step4_extension"
JOBS = ([("loro-mix", s) for s in range(42070, 42074)] +
        [("on-policy-author-shift", s) for s in range(42070, 42074)] +
        [("on-policy", s) for s in (42070, 42072, 42073)])


def directory(method, seed):
    return OUT / f"{method.replace('-', '_')}__seed{seed}"


def run(job):
    method, seed = job
    out = directory(method, seed)
    meta = out / "metadata.json"
    if meta.is_file():
        record = json.loads(meta.read_text(encoding="utf-8"))
        if record["status"] == "complete":
            print("SKIP", out.name, flush=True)
            return 0
    checkpoint = (out / "checkpoint.pkl").is_file()
    if method == "on-policy" and not checkpoint:
        raise FileNotFoundError(f"Stage the historical checkpoint first: {out}")
    cmd = [sys.executable, "-u", "run_gpu_ablation.py", "--method", method,
           "--seed", str(seed), "--blocks", "5990", "--output-dir", str(out)]
    if checkpoint:
        cmd.append("--resume")
    print("RESUME" if checkpoint else "START", out.name, flush=True)
    with (LOG / (out.name + ".log")).open("ab") as log:
        result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    print("EXIT", out.name, result.returncode, flush=True)
    return result.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=["first", "second", "all"], required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    jobs = {"first": JOBS[:6], "second": JOBS[6:], "all": JOBS}[args.batch]
    LOG.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        codes = list(pool.map(run, jobs))
    sys.exit(int(any(codes)))
