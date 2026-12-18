"""Pretrain the paper's MountainCar DoubleDQN on a selected device."""

from __future__ import annotations

import argparse
import hashlib
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import d3rlpy
import torch

from dataset_utils import (
    TRANSITION_FORMATS,
    build_transition_dataset,
    load_mdp_dataset,
    select_first_episodes,
    transition_corpus_from_author_dataset,
)
from experiment_state import atomic_json, fingerprint
from train import (ExperimentConfig, OFFICIAL_DATA, pretrain_ddqn, resolve_device,
                   seed_everything)


ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "results/pretrain_7b_3000_gpu"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        choices=["cuda", "cuda:0"],
        default="cuda:0",
        help="GPU-only formal pretraining",
    )
    parser.add_argument("--seed", type=int, default=42069)
    parser.add_argument(
        "--llm-data-seed",
        type=int,
        default=42069,
        help="Environment seed used to reconstruct the released LLM trajectories",
    )
    parser.add_argument("--pretrain-episodes", type=int, default=10)
    parser.add_argument("--pretrain-steps", type=int, default=3000)
    parser.add_argument("--data-path", default=OFFICIAL_DATA)
    parser.add_argument(
        "--transition-format",
        choices=TRANSITION_FORMATS,
        default="author_shift",
        help="Observation timing fed to d3rlpy",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Request PyTorch deterministic algorithms for this run",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Nonempty output directory: {out}")
    if args.pretrain_episodes <= 0 or args.pretrain_steps <= 0:
        raise ValueError("Pretraining episodes and steps must be positive")

    resolved_device = resolve_device(args.device)
    data_path = Path(args.data_path)
    if not data_path.is_absolute():
        data_path = ROOT / data_path

    cfg = ExperimentConfig(
        seed=args.seed,
        pretrain_episodes=args.pretrain_episodes,
        device=resolved_device,
        pretrain_steps=args.pretrain_steps,
        data_path=str(data_path),
        output_dir=str(out),
    )
    inputs = fingerprint(cfg)
    inputs["runner"] = sha256(Path(__file__))
    inputs["deterministic_requested"] = args.deterministic
    inputs["transition_format"] = args.transition_format
    source_path = Path(cfg.data_path)
    dataset = load_mdp_dataset(source_path)
    selected = select_first_episodes(dataset, cfg.pretrain_episodes)
    corpus = transition_corpus_from_author_dataset(
        selected, args.llm_data_seed
    )
    pretrain_set = build_transition_dataset(
        corpus, args.transition_format
    )

    out.mkdir(parents=True, exist_ok=True)
    work = ROOT / ".runs" / out.name / "pretrain"
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
        if torch.backends.cudnn.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    seed_everything(cfg.seed)
    started = datetime.now(timezone.utc)
    model = pretrain_ddqn(pretrain_set, cfg, resolved_device)
    finished = datetime.now(timezone.utc)

    model_path = out / "model.d3"
    model.save(str(model_path))
    is_cuda = resolved_device.startswith("cuda")
    atomic_json(out / "metadata.json", {
        "created_at": finished.isoformat(),
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "config": asdict(cfg),
        "fingerprint": inputs,
        "device": resolved_device,
        "deterministic": args.deterministic,
        "gpu_name": torch.cuda.get_device_name(0) if is_cuda else None,
        "cuda_version": torch.version.cuda,
        "cuda_capability": list(torch.cuda.get_device_capability(0)) if is_cuda else None,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "torch": torch.__version__,
        "d3rlpy": d3rlpy.__version__,
        "pretrain_episodes": cfg.pretrain_episodes,
        "pretrain_transitions": pretrain_set.transition_count,
        "transition_format": args.transition_format,
        "llm_data_seed": args.llm_data_seed,
        "model_path": str(model_path),
        "model_sha256": sha256(model_path),
        "data_sha256": sha256(source_path),
    })
    print(f"Saved model: {model_path}")
    print(f"Model SHA-256: {sha256(model_path)}")


if __name__ == "__main__":
    main()
