"""Convert the author's legacy DoubleDQN pickle to d3rlpy's .d3 format.

This is a mechanical serialization conversion. It does not train, rebuild or
modify model parameters.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import d3rlpy
import torch


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "model/MountainCar_ddqn_pretrain_7b_3000_steps_10.pkl"
TARGET = SOURCE.with_suffix(".d3")
EXPECTED_D3_SHA256 = (
    "e8a674f99d11ef549c87bcb1f70e04ec736c555f750a84d9f45788e167a248ef"
)


def main() -> None:
    original_load = torch.load

    def cpu_load(*args, **kwargs):
        kwargs["map_location"] = "cpu"
        return original_load(*args, **kwargs)

    torch.load = cpu_load
    try:
        with SOURCE.open("rb") as stream:
            model = pickle.load(stream)
    finally:
        torch.load = original_load

    if not isinstance(model, d3rlpy.algos.DoubleDQN):
        raise TypeError(f"Expected DoubleDQN, got {type(model).__name__}")
    model._device = "cpu:0"
    model.impl._device = "cpu:0"
    model.save(str(TARGET))

    actual = hashlib.sha256(TARGET.read_bytes()).hexdigest()
    if actual != EXPECTED_D3_SHA256:
        raise RuntimeError(
            f"Converted model hash mismatch: {actual} != {EXPECTED_D3_SHA256}"
        )
    print(f"wrote {TARGET}")
    print(f"sha256 {actual}")


if __name__ == "__main__":
    main()
