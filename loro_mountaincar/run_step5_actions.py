"""Resimulate Qwen starts with alternative actions before matched online DDQN."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
from d3rlpy.dataset import Episode

from dataset_utils import (TransitionCorpus, load_mdp_dataset, transition_corpus_from_author_dataset,
                           transition_corpus_sha256)
from experiment_state import atomic_json, load_checkpoint, save_checkpoint
from launch_step5 import LOG, execute
from run_step5_boundary import (BASE, DEVICE, ROOT, SEED, SEEDS, check, enforce_environment,
                                initial_state, new_buffer, read, rng_signature, sha, verify_model)
from run_step5_controls import folder, fresh, save
from run_step5_short import block, snapshot
from train import ExperimentConfig, OFFICIAL_DATA

ARMS = ("permuted", "right")
PERMUTATION_SEED = 20261214
BLOCKS = 1000


def dest(arm, seed):
    return BASE / "mix_actions" / f"mix_{arm}_{seed}"


def jobs():
    for seed in SEEDS:
        for arm in ARMS:
            yield ROOT / "run_step5_actions.py", (arm, seed), dest(arm, seed)


def replay_actions(arm):
    """Change action choices, retaining episode boundaries and exact Gym starts."""
    check(arm in (*ARMS, "llm"), "unknown action source")
    original = load_mdp_dataset(ROOT / OFFICIAL_DATA).episodes[:10]
    reference = transition_corpus_from_author_dataset(SimpleNamespace(episodes=original), SEED)
    check(reference.episode_lengths == [200] * 10, "unexpected reference length")
    a0 = reference.actions.reshape(10, 200)
    np.testing.assert_array_equal(np.bincount(a0.ravel()), [61, 86, 1853])
    if arm == "right":
        acts = np.full_like(a0, 2)
    elif arm == "permuted":
        rng = np.random.Generator(np.random.PCG64(PERMUTATION_SEED))
        acts = np.stack([rng.permutation(row) for row in a0])
        np.testing.assert_array_equal(np.sort(acts, axis=1), np.sort(a0, axis=1))
        check((acts != a0).any(axis=1).all(), "unchanged action sequence")
    else:
        acts = a0
    states = np.empty_like(reference.observations)
    following = np.empty_like(reference.next_observations)
    env = gym.make("MountainCar-v0")
    try:
        env.reset(seed=SEED)
        for i, actions in enumerate(acts):
            obs, _ = env.reset()
            np.testing.assert_array_equal(obs, reference.observations[200*i])
            for k, action in enumerate(actions):
                j = 200*i + k
                states[j] = obs
                obs, reward, terminal, truncated, _ = env.step(int(action))
                check(reward == reference.rewards[j] == -1 and not terminal and
                      truncated == (k == 199) == bool(reference.terminals[j]), "reward or boundary")
                following[j] = obs
    finally:
        env.close()
    corpus = TransitionCorpus(states, following, acts.ravel(), reference.rewards, reference.terminals)
    if arm == "llm":
        check(transition_corpus_sha256(corpus) == transition_corpus_sha256(reference), "identity")
    else:
        check(not np.array_equal(following, reference.next_observations), "states not updated")
    episodes, h = [], hashlib.sha256()
    for i, ref in enumerate(original):
        ix = slice(200*i, 200*(i+1))
        check(ref.terminated, "reference terminal")
        ep = Episode(observations=following[ix].copy(), actions=acts[i, :, None].copy(),
                     rewards=ref.rewards.copy(), terminated=True)
        for name in ("observations", "actions", "rewards"):
            arr, other = getattr(ep, name), getattr(ref, name)
            check(arr.shape == other.shape and arr.dtype == other.dtype, "array format")
            if arm == "llm":
                np.testing.assert_array_equal(arr, other)
            h.update(arr.tobytes())
        episodes.append(ep)
    return episodes, corpus, h.hexdigest()


def prepare(arm, seed):
    check(arm in ARMS and seed in SEEDS, "invalid arm or seed")
    out = dest(arm, seed)
    cfg = ExperimentConfig(method="loro-mix", device="cuda", seed=seed, pretrain_steps=0,
                           online_target_update_interval=200, runs=1)
    episodes, data, replay_hash = replay_actions(arm)
    ref = folder("mix200", seed)
    anchor = read(ref / "provenance.json")
    check(read(ref / "progress.json")["status"] == "complete" and
          anchor["initial_model_sha256"] == sha(ref / "models/b0.d3") and
          anchor["fingerprint"]["dataset_sha256"] == sha(ROOT / OFFICIAL_DATA), "reference")
    config = dict(arm="mix_" + arm, seed=seed, blocks=BLOCKS, target_update_interval=200,
                  transition_format="author_shift", pretrain_steps=0,
                  permutation_seed=PERMUTATION_SEED if arm == "permuted" else None)
    fp = dict(**enforce_environment(cfg), runner=sha(Path(__file__)), resolved_device=DEVICE,
              boundary_lib=sha(ROOT / "run_step5_boundary.py"), short_lib=sha(ROOT / "run_step5_short.py"),
              mix_lib=sha(ROOT / "run_step5_controls.py"), corpus_sha256=transition_corpus_sha256(data),
              replay_sha256=replay_hash, reference=sha(ref / "provenance.json"),
              dataset_sha256=sha(ROOT / OFFICIAL_DATA))
    ckpt = out / "checkpoint.pkl"
    if ckpt.exists():
        prior = read(out / "provenance.json")
        check(prior["fingerprint"] == fp and prior["config"] == config, "resume provenance")
        return out, load_checkpoint(ckpt, config, fp), cfg
    check(not out.exists() or not any(out.iterdir()), "unexpected partial run")
    model, envs = fresh(cfg)
    verify_model(model, initial_state(ref / "models/b0.d3"), 0)
    check(model.config.target_update_interval == 200 and not model.impl.modules.optim.state, "init")
    replay = new_buffer(envs[0], cfg)
    for ep in episodes:
        replay.append_episode(ep)
    rng = rng_signature(envs)
    check(rng == anchor["initial_rng_sha256"] and replay.transition_count == anchor["buffer_count"]
          == 2000, "unmatched RNG or buffer")
    (out / "models").mkdir(parents=True)
    init = out / "models/b0.d3"
    snapshot(init, model)
    atomic_json(out / "provenance.json", dict(config=config, fingerprint=fp, start_step=0,
        initial_model_sha256=sha(init), initial_rng_sha256=rng, buffer_count=replay.transition_count,
        reference_model_sha256=anchor["initial_model_sha256"], optimizer_empty=True))
    state = dict(config=config, fingerprint=fp, model=model, envs=envs, buffer=replay,
                 initial_returns=[], rewards=[])
    save_checkpoint(ckpt, state)
    return out, state, cfg


def run(arm, seed, stop=None):
    out, state, cfg = prepare(arm, seed)
    try:
        current = len(state["rewards"])
        if current == BLOCKS:
            if read(out / "progress.json")["status"] != "complete":
                save(out, state, "complete")
            return
        end = min(stop or BLOCKS, BLOCKS)
        check(current < end, "checkpoint beyond requested stop")
        save(out, state, "running")
        for i in range(current+1, end+1):
            reward = block(state["model"], state["envs"], state["buffer"], cfg)
            state["rewards"].append(reward)
            check(state["model"].grad_step == 200*i, "mix updates")
            if i in (1, 10, 50, 100, 200, 290, 300, 500, BLOCKS):
                snapshot(out / f"models/b{i}.d3", state["model"])
            if i in (1, 290, end) or i % 50 == 0:
                save(out, state, "complete" if i == BLOCKS else "paused" if i == end else "running")
    finally:
        for env in state["envs"]:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["audit", "batch", *ARMS])
    parser.add_argument("seed", type=int, choices=SEEDS, nargs="?")
    parser.add_argument("--stop", type=int)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    a = parser.parse_args()
    if a.arm == "audit":
        for name in ("llm", *ARMS):
            _, c, replay_hash = replay_actions(name)
            print(name, np.bincount(c.actions, minlength=3), c.episode_lengths,
                  transition_corpus_sha256(c), replay_hash)
    elif a.arm == "batch":
        check(a.seed is None and a.stop is None, "batch arguments")
        LOG.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for task in as_completed([pool.submit(execute, j) for j in jobs()]):
                task.result()
    else:
        run(a.arm, a.seed, a.stop)
