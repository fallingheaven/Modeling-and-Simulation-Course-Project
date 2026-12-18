"""Cross online reseeding with evaluation protocol in the shared LORO experiment."""

import argparse
import hashlib
import os
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from experiment_state import atomic_csv, atomic_json, fingerprint
from train import (
    OFFICIAL_DATA, ExperimentConfig, load_mdp_dataset, make_env_pair,
    pretrain_ddqn, run_once, seed_everything, select_first_episodes,
)


def run(reseed, evaluator, seed, rounds):
    root = Path(__file__).resolve().parent
    name = f"{'reset' if reseed else 'continue'}_{evaluator}_{seed}"
    output = root / "results" / "protocol_ablation" / name
    output.mkdir(parents=True, exist_ok=False)
    work = root / ".runs" / "protocol_ablation" / name
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    cfg = ExperimentConfig(protocol=evaluator, seed=seed, runs=rounds,
                           pretrain_steps=3000, device="cpu",
                           data_path=str(root / OFFICIAL_DATA), output_dir=str(output))
    inputs = fingerprint(cfg)
    if inputs["torch_threads"] != 1:
        raise ValueError("Set OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1.")
    source = load_mdp_dataset(cfg.data_path)
    seed_everything(seed)
    model = pretrain_ddqn(select_first_episodes(source, cfg.pretrain_episodes), cfg, "cpu")
    # Use the file already written by fit, without invoking another model operation.
    initial_file, = Path("d3rlpy_logs").glob("DoubleDQN_*/model_3000.d3")
    meta = dict(config=asdict(cfg), fingerprint=inputs, online_reseed=reseed,
                diagnosis_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                pretrained_sha256=hashlib.sha256(initial_file.read_bytes()).hexdigest(),
                completed_rounds=0)
    atomic_json(output / "metadata.json", meta)
    if reseed:
        seed_everything(seed)
    envs = make_env_pair(cfg, seed)
    frames = []
    try:
        for index in range(rounds):
            frame = run_once(cfg, index, shared_algo=model, source_dataset=source, env_pair=envs)
            frames.append(frame)
            atomic_csv(output / "curve_points.csv", pd.concat(frames, ignore_index=True))
            meta["completed_rounds"] = index + 1
            atomic_json(output / "metadata.json", meta)
            print(f"Completed round {index + 1}, return {frame.reward.sum():.0f}", flush=True)
    finally:
        for env in envs:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluator", choices=["legacy", "author"], required=True)
    parser.add_argument("--reseed", action="store_true")
    parser.add_argument("--seed", type=int, default=42069)
    parser.add_argument("--rounds", type=int, default=5, choices=range(1, 6))
    args = parser.parse_args()
    run(args.reseed, args.evaluator, args.seed, args.rounds)
