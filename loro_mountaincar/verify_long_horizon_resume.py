"""Verify that a split long-horizon run exactly matches a continuous run."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiment_state import atomic_json


def assert_nested_equal(first, second) -> None:
    if isinstance(first, torch.Tensor):
        assert isinstance(second, torch.Tensor)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    elif isinstance(first, np.ndarray):
        np.testing.assert_array_equal(first, second)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_nested_equal(first[key], second[key])
    elif isinstance(first, (tuple, list)):
        assert len(first) == len(second)
        for left, right in zip(first, second, strict=True):
            assert_nested_equal(left, right)
    else:
        assert first == second


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuous", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    continuous_scores = pd.read_csv(args.continuous / "online_scores.csv")
    split_scores = pd.read_csv(args.split / "online_scores.csv")
    pd.testing.assert_frame_equal(continuous_scores, split_scores)

    with (args.continuous / "checkpoint.pkl").open("rb") as stream:
        continuous = pickle.load(stream)
    with (args.split / "checkpoint.pkl").open("rb") as stream:
        split = pickle.load(stream)

    assert continuous["rewards"] == split["rewards"]
    for group in ("q_funcs", "targ_q_funcs", "optim"):
        assert_nested_equal(
            getattr(continuous["model"].impl.modules, group).state_dict(),
            getattr(split["model"].impl.modules, group).state_dict(),
        )
    assert_nested_equal(continuous["rng"], split["rng"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(
        args.output,
        {
            "status": "ok",
            "blocks": len(continuous_scores),
            "scores_equal": True,
            "rewards_equal": True,
            "model_q_functions_and_optimizer_equal": True,
            "python_numpy_torch_cuda_rng_equal": True,
        },
    )
    print("Resume equivalence verified")


if __name__ == "__main__":
    main()
