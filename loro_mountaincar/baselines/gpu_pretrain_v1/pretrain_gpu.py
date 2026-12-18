"""Pretrain the paper's MountainCar DoubleDQN on a CUDA device."""

from __future__ import annotations

import argparse
import hashlib
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import d3rlpy
import torch

from dataset_utils import load_mdp_dataset, select_first_episodes
from experiment_state import atomic_json, fingerprint
from train import ExperimentConfig, OFFICIAL_DATA, pretrain_ddqn, seed_everything


ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results/pretrain_7b_3000_gpu"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pretrain-steps", type=int, default=3000)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Nonempty output directory: {out}")
    if args.device not in {"cuda", "cuda:0"}:
        raise ValueError("This provenance script is intended for CUDA training")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    cfg = ExperimentConfig(
        device=args.device,
        pretrain_steps=args.pretrain_steps,
        data_path=str(ROOT / OFFICIAL_DATA),
        output_dir=str(out),
    )
    inputs = fingerprint(cfg)
    source_path = Path(cfg.data_path)
    dataset = load_mdp_dataset(source_path)
    pretrain_set = select_first_episodes(dataset, cfg.pretrain_episodes)

    out.mkdir(parents=True, exist_ok=True)
    work = ROOT / ".runs" / out.name / "pretrain"
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    seed_everything(cfg.seed)
    started = datetime.now(timezone.utc)
    model = pretrain_ddqn(pretrain_set, cfg, args.device)
    finished = datetime.now(timezone.utc)

    model_path = out / "model.d3"
    model.save(str(model_path))
    atomic_json(out / "metadata.json", {
        "created_at": finished.isoformat(),
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "config": asdict(cfg),
        "fingerprint": inputs,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "d3rlpy": d3rlpy.__version__,
        "pretrain_episodes": cfg.pretrain_episodes,
        "pretrain_transitions": pretrain_set.transition_count,
        "model_path": str(model_path),
        "model_sha256": sha256(model_path),
        "data_sha256": sha256(source_path),
    })
    print(f"Saved model: {model_path}")
    print(f"Model SHA-256: {sha256(model_path)}")


if __name__ == "__main__":
    main()
