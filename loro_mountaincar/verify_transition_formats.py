"""Verify standard and author-shifted transition construction before GPU A/B."""

from __future__ import annotations

import argparse
import hashlib
import pickle
import random
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from dataset_utils import (
    TRANSITION_FORMATS,
    TransitionCorpus,
    build_standard_dataset,
    build_transition_dataset,
    episode_returns,
    load_mdp_dataset,
    select_first_episodes,
    transition_corpus_from_author_dataset,
    transition_corpus_sha256,
)
from experiment_state import atomic_json
from train import (
    OFFICIAL_DATA,
    ExperimentConfig,
    collect_random_transition_corpus,
    pretrain_ddqn,
    resolve_device,
    seed_everything,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = (
    ROOT / "results/audits/transition_formats_2026-12-04.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42069)
    parser.add_argument("--pretrain-episodes", type=int, default=10)
    parser.add_argument("--random-episode-length", type=int, default=200)
    parser.add_argument("--pretrain-smoke-steps", type=int, default=5)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def _array_digest(values: np.ndarray) -> str:
    values = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode("ascii"))
    digest.update(str(values.shape).encode("ascii"))
    digest.update(values.tobytes())
    return digest.hexdigest()


def _dataset_observations(dataset) -> np.ndarray:
    return np.concatenate(
        [np.asarray(episode.observations) for episode in dataset.episodes]
    )


def _dataset_actions(dataset) -> np.ndarray:
    return np.concatenate(
        [np.asarray(episode.actions) for episode in dataset.episodes]
    ).reshape(-1)


def _episode_lengths(dataset) -> list[int]:
    return [len(episode.actions) for episode in dataset.episodes]


def _rng_digest() -> str:
    digest = hashlib.sha256()
    digest.update(pickle.dumps(random.getstate(), protocol=5))
    digest.update(pickle.dumps(np.random.get_state(), protocol=5))
    digest.update(torch.get_rng_state().cpu().numpy().tobytes())
    if torch.cuda.is_available():
        for state in torch.cuda.get_rng_state_all():
            digest.update(state.cpu().numpy().tobytes())
    return digest.hexdigest()


def _internal_state_link(corpus: TransitionCorpus) -> dict:
    offset = 0
    matching = 0
    total = 0
    max_difference = 0.0
    for length in corpus.episode_lengths:
        if length > 1:
            actual = corpus.next_observations[offset:offset + length - 1]
            expected = corpus.observations[offset + 1:offset + length]
            equal = np.all(actual == expected, axis=1)
            matching += int(equal.sum())
            total += length - 1
            max_difference = max(
                max_difference,
                float(np.max(np.abs(actual - expected))),
            )
        offset += length
    if total == 0:
        raise ValueError("Corpus has no within-episode state links")
    return {
        "matching_links": matching,
        "total_links": total,
        "all_equal": matching == total,
        "max_absolute_difference": max_difference,
    }


def _verify_format_pair(corpus: TransitionCorpus) -> dict:
    standard = build_transition_dataset(corpus, "standard")
    author_shift = build_transition_dataset(corpus, "author_shift")
    standard_observations = _dataset_observations(standard)
    author_observations = _dataset_observations(author_shift)
    standard_actions = _dataset_actions(standard)
    author_actions = _dataset_actions(author_shift)
    common_actions = np.array_equal(
        standard_actions, author_actions
    )
    result = {
        "transition_counts": {
            "standard": standard.transition_count,
            "author_shift": author_shift.transition_count,
        },
        "episode_lengths": {
            "standard": _episode_lengths(standard),
            "author_shift": _episode_lengths(author_shift),
        },
        "same_transition_count": (
            standard.transition_count == author_shift.transition_count
        ),
        "same_episode_boundaries": (
            _episode_lengths(standard) == _episode_lengths(author_shift)
        ),
        "same_actions": common_actions,
        "standard_uses_action_time_states": np.array_equal(
            standard_observations, corpus.observations
        ),
        "author_shift_uses_poststep_states": np.array_equal(
            author_observations, corpus.next_observations
        ),
        "observations_differ": not np.array_equal(
            standard_observations, author_observations
        ),
        "standard_first_state": standard_observations[0].tolist(),
        "author_shift_first_state": author_observations[0].tolist(),
    }
    expected_true = (
        "same_transition_count",
        "same_episode_boundaries",
        "same_actions",
        "standard_uses_action_time_states",
        "author_shift_uses_poststep_states",
        "observations_differ",
    )
    failed = [name for name in expected_true if not result[name]]
    if failed:
        raise AssertionError(f"Transition format checks failed: {failed}")
    return result


def _check_rng_stability(corpus: TransitionCorpus, seed: int) -> dict:
    seed_everything(seed)
    before = _rng_digest()
    build_standard_dataset(corpus)
    after_standard = _rng_digest()
    seed_everything(seed)
    before_author_shift = _rng_digest()
    build_transition_dataset(corpus, "author_shift")
    after_author_shift = _rng_digest()
    same_initial = before == before_author_shift
    same_after = after_standard == after_author_shift
    if not same_initial or not same_after:
        raise AssertionError("Transition formats consumed different RNG streams")
    return {
        "before": before,
        "before_author_shift": before_author_shift,
        "after_standard": after_standard,
        "after_author_shift": after_author_shift,
        "same_initial_rng": same_initial,
        "same_post_construction_rng": same_after,
        "construction_consumes_rng": before != after_standard,
    }


def _check_online_seed_reset(seed: int) -> dict:
    seed_everything(seed)
    first = _rng_digest()
    seed_everything(seed)
    second = _rng_digest()
    if first != second:
        raise AssertionError("seed_everything did not reset all RNG streams")
    return {
        "digest": first,
        "repeatable": True,
    }


def _check_gpu_pretrain_rng(
    corpora: dict[str, TransitionCorpus],
    seed: int,
    pretrain_steps: int,
) -> dict:
    device = resolve_device("cuda:0")
    if device != "cuda:0":
        raise RuntimeError(f"Expected cuda:0, resolved to {device}")
    if pretrain_steps <= 0:
        raise ValueError("pretrain smoke steps must be positive")

    cfg = ExperimentConfig(
        seed=seed,
        pretrain_steps=pretrain_steps,
        pretrain_steps_per_epoch=pretrain_steps,
        device=device,
    )
    states = {}
    for family, corpus in corpora.items():
        formats = {}
        for transition_format in TRANSITION_FORMATS:
            seed_everything(seed)
            dataset = build_transition_dataset(corpus, transition_format)
            after_data_construction = _rng_digest()
            seed_everything(seed)
            pretrain_initial = _rng_digest()
            pretrain_ddqn(dataset, cfg, device)
            formats[transition_format] = {
                "rng_after_data_construction": after_data_construction,
                "pretrain_initial_rng": pretrain_initial,
                "post_pretrain_rng": _rng_digest(),
            }
        same_pretrain_initial = (
            formats["standard"]["pretrain_initial_rng"]
            == formats["author_shift"]["pretrain_initial_rng"]
        )
        same_post_pretrain = (
            formats["standard"]["post_pretrain_rng"]
            == formats["author_shift"]["post_pretrain_rng"]
        )
        if not same_pretrain_initial or not same_post_pretrain:
            raise AssertionError(
                f"{family} pretraining consumed different random streams"
            )
        states[family] = {
            "same_pretrain_initial_rng": same_pretrain_initial,
            "same_post_pretrain_rng": same_post_pretrain,
            "streams": formats,
        }
    pretrain_initial_digests = {
        stream["pretrain_initial_rng"]
        for family in states.values()
        for stream in family["streams"].values()
    }
    if len(pretrain_initial_digests) != 1:
        raise AssertionError(
            "LLM and random data did not enter pretraining from one RNG state"
        )
    return {
        "device": device,
        "pretrain_steps": pretrain_steps,
        "same_pretrain_initial_rng_across_all_conditions": True,
        "families": states,
    }


def _corpus_record(corpus: TransitionCorpus) -> dict:
    return {
        "transition_count": corpus.transition_count,
        "episode_count": len(corpus.episode_lengths),
        "episode_lengths": corpus.episode_lengths,
        "sha256": transition_corpus_sha256(corpus),
        "array_sha256": {
            name: _array_digest(getattr(corpus, name))
            for name in (
                "observations",
                "next_observations",
                "actions",
                "rewards",
                "terminals",
            )
        },
        "within_episode_state_link": _internal_state_link(corpus),
    }


def main() -> None:
    args = parse_args()
    if args.pretrain_episodes <= 0:
        raise ValueError("pretrain episodes must be positive")
    if args.random_episode_length <= 0:
        raise ValueError("random episode length must be positive")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Audit output already exists: {output}")

    source = load_mdp_dataset(ROOT / OFFICIAL_DATA)
    selected = select_first_episodes(source, args.pretrain_episodes)
    llm_corpus = transition_corpus_from_author_dataset(selected, args.seed)

    random_cfg = ExperimentConfig(
        seed=args.seed,
        pretrain_episodes=args.pretrain_episodes,
        max_episode_len=args.random_episode_length,
        device="cuda",
    )
    random_corpus, random_returns = collect_random_transition_corpus(
        random_cfg, args.seed, args.pretrain_episodes
    )
    random_author_data = build_transition_dataset(
        random_corpus, "author_shift"
    )
    replayed_random = transition_corpus_from_author_dataset(
        random_author_data, args.seed
    )
    replay_arrays_equal = all(
        np.array_equal(
            getattr(random_corpus, name),
            getattr(replayed_random, name),
        )
        for name in (
            "observations",
            "next_observations",
            "actions",
            "rewards",
            "terminals",
        )
    )
    if not replay_arrays_equal:
        raise AssertionError("Random corpus failed environment replay")

    corpora = {"llm": llm_corpus, "random": random_corpus}
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "pretrain_episodes": args.pretrain_episodes,
        "random_episode_length": args.random_episode_length,
        "source": {
            "data_path": str((ROOT / OFFICIAL_DATA).resolve()),
            "data_sha256": hashlib.sha256(
                (ROOT / OFFICIAL_DATA).read_bytes()
            ).hexdigest(),
            "llm_episode_returns": episode_returns(selected),
            "random_episode_returns": random_returns,
        },
        "corpora": {
            family: _corpus_record(corpus)
            for family, corpus in corpora.items()
        },
        "format_checks": {
            family: _verify_format_pair(corpus)
            for family, corpus in corpora.items()
        },
        "random_environment_replay": {
            "all_arrays_equal": replay_arrays_equal,
            "transition_count": replayed_random.transition_count,
            "episode_lengths": replayed_random.episode_lengths,
        },
        "rng_checks": {
            family: _check_rng_stability(corpus, args.seed)
            for family, corpus in corpora.items()
        },
        "online_seed_reset": _check_online_seed_reset(args.seed),
        "gpu": {
            "available": torch.cuda.is_available(),
            "resolved_device": resolve_device("cuda:0"),
            "name": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
            "pretrain_rng": _check_gpu_pretrain_rng(
                corpora, args.seed, args.pretrain_smoke_steps
            ),
        },
        "config": asdict(random_cfg),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    atomic_json(output, report)
    print(f"Transition audit written: {output}")
    print(
        "LLM/random corpora, both formats, RNG streams, and CUDA smoke passed"
    )


if __name__ == "__main__":
    main()
