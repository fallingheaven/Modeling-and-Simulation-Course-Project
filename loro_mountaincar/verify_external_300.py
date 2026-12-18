"""Verify external-weight loading and resumed 300-point reproducibility."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from compare_pretrain_repeats import (actions_for, load_model,
                                      parameter_difference, random_states)
from experiment_state import atomic_json
from verify_long_horizon_resume import assert_nested_equal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-model", type=Path, required=True)
    parser.add_argument("--continuous", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    continuous_curves = pd.read_csv(args.continuous / "curve_points.csv")
    split_curves = pd.read_csv(args.split / "curve_points.csv")
    pd.testing.assert_frame_equal(continuous_curves, split_curves)

    with (args.continuous / "checkpoint.pkl").open("rb") as stream:
        continuous = pickle.load(stream)
    with (args.split / "checkpoint.pkl").open("rb") as stream:
        split = pickle.load(stream)

    continuous_model = continuous["shared_algo"]
    split_model = split["shared_algo"]
    for group in ("q_funcs", "targ_q_funcs", "optim"):
        assert_nested_equal(
            getattr(continuous_model.impl.modules, group).state_dict(),
            getattr(split_model.impl.modules, group).state_dict(),
        )
    assert_nested_equal(continuous["rng"], split["rng"])

    source_model = load_model(args.source_model)
    initial_model = load_model(args.continuous / "models/initial.d3")
    max_diff, mean_diff = parameter_difference(source_model, initial_model)
    states = random_states()
    action_agreement = float(np.mean(
        actions_for(source_model, states) == actions_for(initial_model, states)
    ))

    source_sha = hashlib.sha256(args.source_model.read_bytes()).hexdigest()
    source_meta = json.loads(
        (args.continuous / "pretrained_source.json").read_text(encoding="utf-8")
    )
    run_meta = json.loads(
        (args.continuous / "metadata.json").read_text(encoding="utf-8")
    )
    assert source_sha == source_meta["sha256"]
    assert source_sha == run_meta["fingerprint"]["external_pretrained_model"]["sha256"]
    assert max_diff == 0 and mean_diff == 0 and action_agreement == 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(
        args.output,
        {
            "status": "ok",
            "source_model_sha256": source_sha,
            "initial_model_parameter_max_abs_diff": max_diff,
            "initial_model_parameter_mean_abs_diff": mean_diff,
            "initial_model_action_agreement": action_agreement,
            "curve_rows": len(continuous_curves),
            "continuous_equals_resumed": True,
            "model_optimizer_and_rng_equal": True,
        },
    )
    print("External-weight and resume verification passed")


if __name__ == "__main__":
    main()
