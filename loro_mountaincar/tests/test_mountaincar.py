import pickle
from pathlib import Path

import pytest

from mountaincar_core import build_user_prompt, parse_llm_action, translate_observation


def test_observation_format_matches_official_source():
    assert translate_observation([-0.541, 0.0]) == (
        "The car is positioned at -0.541, with a velocity of 0.000 "
        "towards the left."
    )
    assert translate_observation([0.1, 0.004]) == (
        "The car is positioned at 0.100, with a velocity of 0.004 "
        "towards the right."
    )


def test_user_prompt_matches_official_source():
    assert build_user_prompt([-0.5, 0.0]) == (
        "The car is positioned at -0.500, with a velocity of 0.000 "
        "towards the left.\nThink step by step."
    )


def test_last_digit_takes_precedence():
    assert parse_llm_action("I first considered 1, but Action: 3") == 2
    assert parse_llm_action("Action 1 (Accelerate Left): candidate only") == 0


def test_invalid_last_digit_uses_first_directional_word():
    # The source checks "left" before "right" and does not search backward.
    assert parse_llm_action("I considered moving left, but right is option 4") == 0
    assert parse_llm_action("Move right; invalid score 99") == 2


def test_parser_fallback_is_neutral():
    assert parse_llm_action("I cannot determine a direction.") == 1


def test_released_qwen_dataset_shape_and_return():
    from dataset_utils import episode_lengths, episode_returns, load_mdp_dataset

    path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "MountainCar_Qwen2.5-7B-Instruct_Neps_30_20250415095844.pkl"
    )
    dataset = load_mdp_dataset(path)
    assert len(dataset.episodes) == 30
    assert dataset.transition_count == 6000
    assert set(episode_lengths(dataset)) == {200}
    assert set(episode_returns(dataset)) == {-200.0}


def test_released_evaluation_cache_has_five_sequential_runs():
    path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "cache_MountainCar_Neps_10.pkl"
    )
    with path.open("rb") as stream:
        cache = pickle.load(stream)
    assert all(f"pretrain_7b_1000_{index}" in cache for index in range(5))
    assert all(f"online_{index}" in cache for index in range(5))
    # Cache prefixes differ across rounds; this does not establish a causal
    # effect of model reuse or prove that the training budgets were identical.
    assert set(cache["pretrain_7b_1000_0"][:290]) == {-200.0}
    assert any(value > -200.0 for value in cache["pretrain_7b_1000_3"][:290])


def test_paper_300_metric_matches_released_cache_labels():
    path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "cache_MountainCar_Neps_10.pkl"
    )
    with path.open("rb") as stream:
        cache = pickle.load(stream)

    expected_means = {
        "pretrain_7b_1000": -51611.6,
        "pretrain_7b_3000": -45453.2,
    }
    for prefix, expected in expected_means.items():
        runs = [cache[f"{prefix}_{index}"] for index in range(5)]
        assert all(len(run) == 5990 for run in runs)
        paper_300 = [
            10 * -200.0 + sum(run[:290])
            for run in runs
        ]
        assert sum(paper_300) / len(paper_300) == pytest.approx(
            expected, abs=1e-9
        )

    assert all(len(cache[f"online_{index}"]) == 6000 for index in range(5))
