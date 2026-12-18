"""Test pretraining seed placement against the frozen RTX 4090 baseline."""
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
FROZEN = ROOT / "baselines/gpu_pretrain_v1"
BASE = ROOT / "results/pretrain_7b_3000_gpu"
SEED = 42069
BLOCKS = 5990
FLOOR = 1000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pretrain():
    sys.path.insert(0, str(FROZEN))
    from pretrain_gpu import (ExperimentConfig, OFFICIAL_DATA, fingerprint,
                              load_mdp_dataset, select_first_episodes,
                              seed_everything, pretrain_ddqn, atomic_json)

    baseline = json.loads((BASE / "metadata.json").read_text(encoding="utf-8"))
    assert torch.cuda.get_device_name(0) == baseline["gpu_name"]
    torch.set_num_threads(baseline["fingerprint"]["torch_threads"])
    data = ROOT / OFFICIAL_DATA
    for order in ("after", "before"):
        where = OUT / order
        where.mkdir()
        cfg = ExperimentConfig(seed=SEED, pretrain_steps=3000, device="cuda:0",
                               data_path=str(data), output_dir=str(where))
        fp = fingerprint(cfg)
        assert fp == baseline["fingerprint"]
        os.chdir(where)
        if order == "before":
            seed_everything(SEED)
        dataset = select_first_episodes(load_mdp_dataset(data), 10)
        if order == "after":
            seed_everything(SEED)
        assert dataset.transition_count == 2000
        model = pretrain_ddqn(dataset, cfg, "cuda:0")
        assert model.grad_step == 3000
        path = where / "model.d3"
        model.save(str(path))
        if order == "after":
            assert sha(path) == sha(BASE / "model.d3") == baseline["model_sha256"]
        atomic_json(where / "metadata.json", dict(
            config=vars(cfg), fingerprint=fp, device="cuda:0", gpu_name=baseline["gpu_name"],
            model_sha256=sha(path), data_sha256=sha(data), seed_position=order,
            pretrain_transitions=dataset.transition_count))
        print(order, sha(path), flush=True)


def online():
    sys.path.insert(0, str(ROOT))
    import run_gpu_ablation as runner
    from experiment_state import atomic_csv, atomic_json

    directory = OUT / "online_before"
    terminal = False

    class FloorReached(Exception):
        pass

    def save_csv(path, frame):
        nonlocal terminal
        atomic_csv(path, frame)
        if path.name == "online_scores.csv":
            scores = frame.reward
            terminal = ((scores > -200).any() and len(scores) >= FLOOR
                        and (scores.tail(FLOOR) == -200).all())

    def save_json(path, record):
        if path.name == "progress.json" and record.get("status") == "running" and terminal:
            atomic_json(path, dict(record, status="stopped_at_floor", stop_window=FLOOR))
            raise FloorReached()
        atomic_json(path, record)

    resume = "--resume" in sys.argv
    sys.argv = ["run_gpu_ablation.py", "--method", "loro", "--seed", str(SEED),
                "--blocks", str(BLOCKS), "--pretrained-model", str(OUT / "before/model.d3"),
                "--output-dir", str(directory)]
    if resume:
        sys.argv.append("--resume")
    assert torch.get_num_threads() == 16
    runner.atomic_csv, runner.atomic_json = save_csv, save_json
    try:
        runner.main()
    except FloorReached:
        print("Stopped at saved checkpoint after sustained floor.", flush=True)


if __name__ == "__main__":
    if "--online" in sys.argv:
        online()
    else:
        pretrain()
