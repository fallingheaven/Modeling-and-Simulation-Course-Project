"""Local, trusted round-boundary checkpoints (including optimizer and RNG state)."""

import hashlib
import importlib.metadata
import json
import pickle
import random
from pathlib import Path

import numpy as np
import torch


def fingerprint(cfg):
    root = Path(__file__).resolve().parent
    files = {name: root / name for name in
             ("train.py", "experiment_state.py", "dataset_utils.py", "mountaincar_core.py")}
    if cfg.method in {"loro", "loro-mix", "llm-only"}:
        files["dataset"] = Path(cfg.data_path)
    if cfg.pretrained_model:
        files["pretrained_model"] = Path(cfg.pretrained_model)
    return {
        "files": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                  for name, path in files.items()},
        "versions": {name: importlib.metadata.version(name)
                     for name in ("torch", "d3rlpy", "gymnasium", "numpy")},
        "torch_threads": torch.get_num_threads(),
    }


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def atomic_csv(path, frame):
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def save_checkpoint(path, state):
    state = dict(state, schema_version=1, rng={
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    })
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        pickle.dump(state, stream, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def load_checkpoint(path, config, inputs):
    # This file contains executable pickle objects. Load only your own checkpoints.
    with path.open("rb") as stream:
        state = pickle.load(stream)
    if state.get("schema_version") != 1:
        raise ValueError("Unsupported checkpoint schema")
    if state["config"] != config:
        raise ValueError("Resume configuration differs; use the original arguments")
    if state["fingerprint"] != inputs:
        raise ValueError("Resume code, data, dependencies or thread count differs")
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state_all(rng["cuda"])
    return state
