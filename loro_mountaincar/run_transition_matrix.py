"""Run the controlled transition matrix with bounded concurrency."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parent
METHODS = (
    "llm-standard",
    "llm-author-shift",
    "random-standard",
    "random-author-shift",
)
DEFAULT_OUTPUT_ROOT = ROOT / "results/gpu_transition_ablation_controlled_5seed"
DEFAULT_LOG_DIR = ROOT / ".runs/transition_matrix"


@dataclass(frozen=True)
class Job:
    seed: int
    method: str

    @property
    def directory_name(self) -> str:
        return f"{self.method.replace('-', '_')}__seed{self.seed}"

    @property
    def log_stem(self) -> str:
        return f"{self.seed}_{self.method.replace('-', '_')}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42070, 42071, 42072, 42073])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--blocks", type=int, default=5990)
    parser.add_argument("--llm-data-seed", type=int, default=42069)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    return parser.parse_args()


def build_command(
    args: argparse.Namespace, job: Job, resume: bool = False
) -> list[str]:
    output_dir = args.output_root / job.directory_name
    command = [
        sys.executable,
        "run_gpu_ablation.py",
        "--method",
        job.method,
        "--seed",
        str(job.seed),
        "--llm-data-seed",
        str(args.llm_data_seed),
        "--blocks",
        str(args.blocks),
        "--output-dir",
        str(output_dir),
    ]
    if resume:
        command.append("--resume")
    return command


def main() -> None:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    if args.blocks <= 0:
        raise ValueError("blocks must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds must be unique")

    args.output_root.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    jobs = [Job(seed, method) for seed in args.seeds for method in METHODS]
    running: list[tuple[Job, subprocess.Popen, object, object]] = []
    completed: list[tuple[Job, int]] = []
    pending = list(jobs)

    def launch(job: Job) -> None:
        output_dir = args.output_root / job.directory_name
        can_resume = (output_dir / "checkpoint.pkl").is_file()
        if output_dir.exists() and any(output_dir.iterdir()) and not can_resume:
            raise FileExistsError(f"Refusing to overwrite nonempty directory: {output_dir}")
        stdout = (args.log_dir / f"{job.log_stem}.log").open("w", encoding="utf-8")
        stderr = (args.log_dir / f"{job.log_stem}.err.log").open("w", encoding="utf-8")
        process = subprocess.Popen(
            build_command(args, job, resume=can_resume),
            cwd=ROOT,
            stdout=stdout,
            stderr=stderr,
            text=True,
        )
        running.append((job, process, stdout, stderr))
        print(
            f"START seed={job.seed} method={job.method} "
            f"resume={can_resume} pid={process.pid}",
            flush=True,
        )

    try:
        while pending or running:
            while pending and len(running) < args.workers:
                launch(pending.pop(0))
            time.sleep(5)
            still_running = []
            for job, process, stdout, stderr in running:
                return_code = process.poll()
                if return_code is None:
                    still_running.append((job, process, stdout, stderr))
                    continue
                stdout.close()
                stderr.close()
                completed.append((job, return_code))
                print(
                    f"EXIT seed={job.seed} method={job.method} "
                    f"code={return_code}",
                    flush=True,
                )
            running = still_running
    finally:
        for _, process, stdout, stderr in running:
            if process.poll() is None:
                process.terminate()
            stdout.close()
            stderr.close()

    failed = [(job, code) for job, code in completed if code != 0]
    print(
        f"Completed {len(completed) - len(failed)}/{len(jobs)} jobs; "
        f"failed={len(failed)}",
        flush=True,
    )
    if failed:
        for job, code in failed:
            print(f"FAILED seed={job.seed} method={job.method} code={code}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
