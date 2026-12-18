"""Migrate only the three identified local Dec 2 online checkpoints into new directories.

The full Dec 2 runner is unavailable. Retain both fingerprints and all original
files. Strict load_checkpoint checks still apply before and after migration.
"""
import hashlib
import json
import pickle
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiment_state import atomic_json, fingerprint, load_checkpoint
from run_step4_extension import ROOT, directory
from train import ExperimentConfig, OFFICIAL_DATA, resolve_device

OLD = ROOT / "results/gpu_ablation_6000_resumable"
COUNTS = {42070: 950, 42072: 400, 42073: 350}
OLD_RUNNER = "6f2bb4ed0e794f5452d25fde927fd18e3ff56ab9a6b83fd43d6e8050e4d070de"
NEW_RUNNER = "0a6e58572744db29e894d8c07fe72fbdde97ecbbefd1de5f9e19224cf85f185b"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def equal(a, b):
    if isinstance(a, torch.Tensor):
        check(a.device == b.device and torch.equal(a, b), "tensor mismatch")
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        check(a.keys() == b.keys(), "state keys")
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        check(len(a) == len(b), "state length")
        for x, y in zip(a, b):
            equal(x, y)
    else:
        check(a == b, "unequal state")


def stage(seed, blocks):
    src = OLD / f"onpolicy__seed{seed}"
    out = directory("on-policy", seed)
    check(not out.exists(), f"Already staged: {out}")
    anchor = json.loads((OLD / "onpolicy__seed42071/metadata.json").read_text(encoding="utf-8"))
    old = anchor["fingerprint"]
    check(anchor["status"] == "complete" and old["runner"] == OLD_RUNNER, "old runner")
    cfg = ExperimentConfig(method="on-policy", device="cuda", episodes=6000,
                           seed=seed, pretrain_steps=3000, output_dir=str(src),
                           data_path=str(ROOT / OFFICIAL_DATA))
    current = dict(fingerprint(cfg), resolved_device=resolve_device("cuda"),
                   runner=sha(ROOT / "run_gpu_ablation.py"))
    check(current["runner"] == NEW_RUNNER, "unexpected destination runner")
    for k in ("versions", "torch_threads", "resolved_device"):
        check(old[k] == current[k], k)
    for k in ("experiment_state.py", "mountaincar_core.py"):
        check(old["files"][k] == current["files"][k], k)
    state = load_checkpoint(src / "checkpoint.pkl", asdict(cfg), old)
    scores = pd.read_csv(src / "online_scores.csv")
    check(len(scores) == blocks and scores.seed.eq(seed).all()
          and scores.method.eq("on-policy").all() and not state["initial_returns"], "identity")
    np.testing.assert_array_equal(scores.episode, np.arange(1, blocks + 1))
    np.testing.assert_array_equal(scores.reward, state["rewards"])
    model = state["model"]
    check(model.grad_step == blocks * 200 - 258 and model._device == "cuda:0", "model")
    for key in ("batch_size", "gamma", "learning_rate"):
        check(getattr(model.config, key) == getattr(cfg, key), key)
    check(model.config.target_update_interval == cfg.online_target_update_interval, "target")
    check(state["buffer"]._buffer._limit == cfg.buffer_size, "FIFO capacity")
    check(all(e.spec.id == cfg.env_id for e in state["envs"]), "env id")

    cfg.output_dir = str(out)
    # Preserve the stored RNG object. Do not replace it with this process's RNG.
    staged = dict(state, config=asdict(cfg), fingerprint=current)
    out.mkdir(parents=True)
    (out / "models").mkdir()
    tmp = out / "staging.tmp"
    with tmp.open("xb") as f:
        pickle.dump(staged, f, protocol=pickle.HIGHEST_PROTOCOL)
    restored = load_checkpoint(tmp, asdict(cfg), current)
    equal(state["rng"], restored["rng"])
    equal(state["rewards"], restored["rewards"])
    equal(model.grad_step, restored["model"].grad_step)
    for key in ("q_funcs", "targ_q_funcs", "optim"):
        equal(getattr(model.impl.modules, key).state_dict(),
              getattr(restored["model"].impl.modules, key).state_dict())
    for key in ("envs", "buffer"):
        equal(pickle.dumps(state[key]), pickle.dumps(restored[key]))
    atomic_json(out / "migration.json", {
        "source": src.relative_to(ROOT).as_posix(), "blocks": blocks,
        "source_sha256": sha(src / "checkpoint.pkl"),
        "source_csv_sha256": sha(src / "online_scores.csv"),
        "staged_sha256": sha(tmp), "old_fingerprint": old, "new_fingerprint": current,
        "grad_step": model.grad_step, "buffer_count": state["buffer"].transition_count,
        "verified_equal": ["rewards", "grad_step", "q_funcs", "targ_q_funcs",
                           "optim", "buffer", "envs", "rng"],
        "limitation": "Cross-version continuation. Original runner source unavailable."
    })
    tmp.rename(out / "checkpoint.pkl")
    print("Verified", seed, blocks, model.grad_step, flush=True)


if __name__ == "__main__":
    for seed, blocks in COUNTS.items():
        stage(seed, blocks)
