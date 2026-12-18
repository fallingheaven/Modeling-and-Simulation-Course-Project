"""Small CPU checks of recording, corpus reuse and scoring. No DDQN training."""
import gymnasium as gym
import numpy as np
import pytest

import run_gpu_ablation as runner
from compare_step4_gpu import curve_metrics
from dataset_utils import TransitionCorpus, transition_corpus_sha256
from train import ExperimentConfig


def test_policy_recorder_and_resume_do_not_recollect(tmp_path, monkeypatch):
    env = runner.PolicyRecorder(gym.make("MountainCar-v0", max_episode_steps=4))
    try:
        env.reset(seed=42069)
        for _ in range(2):
            state, _ = env.reset()
            for action in [1, 0, 2, 0]:
                post, *_ = env.step(action)
                np.testing.assert_array_equal(env.rows[-1][0], state)
                np.testing.assert_array_equal(env.rows[-1][1], post)
                state = post
            env.reset()
    finally:
        env.close()

    corpus = TransitionCorpus(*(np.asarray(col) for col in zip(*env.rows)))
    assert corpus.episode_lengths == [4, 4]
    np.savez_compressed(tmp_path / "policy_corpus.npz", **vars(corpus))
    monkeypatch.setattr(runner, "collect_policy_corpus",
                        lambda cfg: pytest.fail("resume must use the saved corpus"))
    cfg = ExperimentConfig(method="on-policy-author-shift", output_dir=str(tmp_path),
                           pretrain_episodes=2, max_episode_len=4)
    dataset, returns, saved = runner.prepare_transition_data(
        cfg, cfg.method, 42069, resume=True
    )
    assert transition_corpus_sha256(saved) == transition_corpus_sha256(corpus)
    assert returns == [-4, -4]
    np.testing.assert_array_equal(
        np.concatenate([episode.observations for episode in dataset.episodes]),
        corpus.next_observations,
    )


def test_crossing_at_last_block_is_distinct_from_never():
    failure = curve_metrics([-200] * 5990)
    assert failure["first_10avg_ge_-170"] is None
    assert failure["learning_curve_area"] == 0
    last = curve_metrics([-200] * 5980 + [-170] * 10)
    assert last["first_10avg_ge_-170"] == 5990
    assert last["first_improved_online_block"] == 5981
    assert last["first_50avg_ge_-150"] is None
    assert last["learning_curve_area"] == 300
