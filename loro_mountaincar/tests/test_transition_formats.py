from pathlib import Path

import numpy as np
import pytest

from dataset_utils import (
    TransitionCorpus,
    build_author_shift_dataset,
    build_standard_dataset,
    build_transition_dataset,
    load_mdp_dataset,
    select_first_episodes,
    transition_corpus_from_author_dataset,
)
from train import ExperimentConfig, collect_random_transition_corpus


def synthetic_corpus() -> TransitionCorpus:
    current = np.asarray(
        [[-0.5, 0.0], [-0.49, 0.01], [-0.48, 0.02], [-0.47, -0.01]],
        dtype=np.float32,
    )
    following = np.asarray(
        [[-0.49, 0.01], [-0.48, 0.02], [-0.47, -0.01], [-0.46, -0.02]],
        dtype=np.float32,
    )
    return TransitionCorpus(
        observations=current,
        next_observations=following,
        actions=np.asarray([2, 1, 0, 2]),
        rewards=np.asarray([-1.0, -1.0, -1.0, -1.0]),
        terminals=np.asarray([0.0, 1.0, 0.0, 1.0]),
    )


def flattened_observations(dataset):
    return np.concatenate(
        [np.asarray(episode.observations) for episode in dataset.episodes]
    )


def flattened_actions(dataset):
    return np.concatenate(
        [np.asarray(episode.actions) for episode in dataset.episodes]
    ).reshape(-1)


def test_transition_formats_only_change_observation_timing():
    corpus = synthetic_corpus()
    standard = build_standard_dataset(corpus)
    author_shift = build_author_shift_dataset(corpus)

    assert standard.transition_count == author_shift.transition_count == 4
    assert [len(e.actions) for e in standard.episodes] == [2, 2]
    assert [len(e.actions) for e in author_shift.episodes] == [2, 2]
    assert np.array_equal(flattened_actions(standard), corpus.actions)
    assert np.array_equal(flattened_actions(author_shift), corpus.actions)
    assert np.array_equal(
        flattened_observations(standard), corpus.observations
    )
    assert np.array_equal(
        flattened_observations(author_shift), corpus.next_observations
    )


def test_dispatch_rejects_unknown_transition_format():
    with pytest.raises(ValueError, match="Unknown transition format"):
        build_transition_dataset(synthetic_corpus(), "unknown")


def test_corpus_rejects_misaligned_arrays():
    corpus = synthetic_corpus()
    with pytest.raises(ValueError, match="actions has"):
        TransitionCorpus(
            observations=corpus.observations,
            next_observations=corpus.next_observations,
            actions=corpus.actions[:-1],
            rewards=corpus.rewards,
            terminals=corpus.terminals,
        )


def test_released_llm_states_replay_exactly_for_both_formats():
    path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "MountainCar_Qwen2.5-7B-Instruct_Neps_30_20250415095844.pkl"
    )
    dataset = load_mdp_dataset(path)
    stored = np.concatenate(
        [np.asarray(episode.observations) for episode in dataset.episodes[:2]]
    )
    corpus = transition_corpus_from_author_dataset(
        select_first_episodes(dataset, 2),
        42069,
    )

    # The first two episodes are enough to prove the state reconstruction.  The
    # full corpus is checked by verify_transition_formats.py.
    assert np.array_equal(corpus.next_observations, stored)
    assert corpus.episode_lengths == [200, 200]
    standard = build_standard_dataset(corpus)
    author_shift = build_author_shift_dataset(corpus)
    assert np.array_equal(
        flattened_observations(standard), corpus.observations
    )
    assert np.array_equal(
        flattened_observations(author_shift), corpus.next_observations
    )
    assert np.array_equal(
        flattened_actions(standard), flattened_actions(author_shift)
    )


def test_random_corpus_is_deterministic_before_format_selection():
    cfg = ExperimentConfig(
        env_id="MountainCar-v0",
        max_episode_len=20,
        pretrain_episodes=2,
    )
    first, first_returns = collect_random_transition_corpus(cfg, 42069, 2)
    second, second_returns = collect_random_transition_corpus(cfg, 42069, 2)

    assert first_returns == second_returns
    assert np.array_equal(first.observations, second.observations)
    assert np.array_equal(first.next_observations, second.next_observations)
    assert np.array_equal(first.actions, second.actions)
    assert np.array_equal(first.rewards, second.rewards)
    assert np.array_equal(first.terminals, second.terminals)
