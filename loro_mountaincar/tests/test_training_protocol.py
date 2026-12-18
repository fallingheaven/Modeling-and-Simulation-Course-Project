import json
import pickle
from dataclasses import replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
import torch

from d3rlpy.metrics import EnvironmentEvaluator
from train import ExperimentConfig, evaluate_online, run_experiment


class NeutralPolicy:
    def predict(self, observations):
        return np.ones(len(observations), dtype=int)


def test_author_evaluation_uses_training_env_and_matches_rng():
    cfg = ExperimentConfig(protocol="author")
    train_env, reference_env = gym.make(cfg.env_id), gym.make(cfg.env_id)
    train_env.reset(seed=12)
    reference_env.reset(seed=12)
    np.random.seed(19)
    result = evaluate_online(NeutralPolicy(), train_env, None, cfg)
    next_random = np.random.random()
    np.random.seed(19)
    expected = EnvironmentEvaluator(reference_env, n_trials=1)(NeutralPolicy(), None)
    assert result == expected
    assert next_random == np.random.random()
    np.testing.assert_array_equal(train_env.unwrapped.state, reference_env.unwrapped.state)
    train_env.close()
    reference_env.close()


def test_legacy_evaluation_uses_separate_env_without_numpy_draws():
    cfg = ExperimentConfig(protocol="legacy")
    env = gym.make(cfg.env_id)
    env.reset(seed=12)
    np.random.seed(19)
    expected = np.random.random()
    np.random.seed(19)
    assert evaluate_online(NeutralPolicy(), None, env, cfg) == -200
    assert np.random.random() == expected
    env.close()


def assert_nested_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_nested_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_nested_equal(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("protocol", ["author", "legacy"])
def test_resume_matches_uninterrupted_weights_optimizer_and_rng(tmp_path, monkeypatch, protocol):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)  # Keep training logs outside the repository.
    torch.set_num_threads(1)
    cfg = ExperimentConfig(
        protocol=protocol, runs=2, episodes=12, pretrain_steps=4,
        pretrain_steps_per_epoch=2, batch_size=8, max_episode_len=16,
        data_path=str(root / ExperimentConfig.data_path), device="cpu",
        output_dir=str(tmp_path / "continuous"))
    expected = run_experiment(cfg)
    split = replace(cfg, output_dir=str(tmp_path / "resumed"))
    run_experiment(split, stop_after_runs=1)
    meta = json.loads((Path(split.output_dir) / "metadata.json").read_text(encoding="utf-8"))
    assert meta["status"] == "partial" and meta["completed_runs"] == 1
    # Simulate a crash between checkpoint commit and CSV publication.
    (Path(split.output_dir) / "round_01.csv").unlink()
    with pytest.raises(ValueError, match="configuration differs"):
        run_experiment(replace(split, pretrain_steps=6), resume=True)
    actual = run_experiment(split, resume=True)
    assert (Path(split.output_dir) / "round_01.csv").exists()
    pd.testing.assert_frame_equal(actual, expected)
    states = []
    for directory in (cfg.output_dir, split.output_dir):
        with (Path(directory) / "checkpoint.pkl").open("rb") as stream:
            states.append(pickle.load(stream))
        assert (Path(directory) / "round_02.csv").exists()
        assert (Path(directory) / "models/round_02.d3").exists()
    left, right = [s["shared_algo"] for s in states]
    assert left.grad_step == right.grad_step and left.grad_step > cfg.pretrain_steps
    for name in ("q_funcs", "targ_q_funcs", "optim"):
        assert_nested_equal(getattr(left.impl.modules, name).state_dict(),
                            getattr(right.impl.modules, name).state_dict())
    assert_nested_equal(states[0]["rng"], states[1]["rng"])
    assert actual.seed.unique().tolist() == [cfg.seed]
    with pytest.raises(FileExistsError):
        run_experiment(split)


def test_independent_seed_labels_and_models(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    torch.set_num_threads(1)
    cfg = ExperimentConfig(
        runs=2, episodes=11, pretrain_steps=2, pretrain_steps_per_epoch=2,
        batch_size=8, max_episode_len=16, independent_seeds=True, device="cpu",
        data_path=str(root / ExperimentConfig.data_path), output_dir=str(tmp_path / "independent"))
    run_experiment(cfg, stop_after_runs=1)
    curves = run_experiment(cfg, resume=True)
    assert curves.groupby("run").seed.first().tolist() == [42069, 42070]
    assert (Path(cfg.output_dir) / "models/round_02.d3").exists()
