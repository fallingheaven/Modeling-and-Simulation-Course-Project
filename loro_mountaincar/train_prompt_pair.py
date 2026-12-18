"""Original LORO, changing only the source of the 10 post-action episodes.

For a floor effect the optional 1,000-block checkpoint continues the very same
environment, RNG stream, model, optimizer, counter and replay buffer at block 290.
"""
import argparse
from pathlib import Path

import numpy as np
from d3rlpy.logging import NoopAdapterFactory

from dataset_utils import (TransitionCorpus, build_transition_dataset, episode_returns,
                           transition_corpus_sha256)
from experiment_state import load_checkpoint
from prompt_pair import (ARMS, BASE, DATA, EXTRA, ROOT, SEEDS, STEPS, corpus, digest,
                         ensure, load_group, read, save)
from run_step5_boundary import (DEVICE, enforce_environment, initial_state, new_buffer,
                                reload_offline, rng_signature, verify_model)
from run_step5_short import OFFSET, block, location, publish, snapshot
from train import ExperimentConfig, double_dqn_config, make_env_pair, seed_everything


def inputs(arm, limit):
    data = corpus(load_group(arm, 0))
    if limit:
        ensure(0 < limit <= len(data.actions), "invalid matched transition budget")
        if limit < len(data.actions):
            parts = {key: np.copy(value[:limit]) for key, value in vars(data).items()}
            parts["terminals"][-1] = 1
            data = TransitionCorpus(**parts)
    return data


def train_dir(arm, seed, limit=0):
    kind = "train" if not limit else f"matched_{limit}"
    return BASE / kind / f"{arm}_{seed}"


def settings(arm, seed, limit):
    data = inputs(arm, limit)
    cfg = ExperimentConfig(method="llm-author-shift", pretrain_steps=3000, seed=seed,
                           pretrain_episodes=10, device="cuda", online_target_update_interval=200)
    fp = dict(**enforce_environment(cfg), transition_format="author_shift",
              corpus=transition_corpus_sha256(data), collection=digest(DATA / f"{arm}0.npz"),
              protocol=digest(DATA / "protocol.json"), runner=digest(Path(__file__)),
              dependencies={p: digest(ROOT / p) for p in (
                  "prompt_pair.py", "run_step5_boundary.py", "run_step5_short.py")})
    ensure(cfg.batch_size == 256 and cfg.gamma == .99 and cfg.learning_rate == 5e-5 and
           cfg.epsilon == .1 and cfg.max_episode_len == 200 and cfg.buffer_size == 100000,
           "unexpected hyperparameters")
    return data, cfg, fp


def pretrain(out, data, cfg, fp):
    store = out / "offline"
    meta = store / "provenance.json"
    final = store / "model_3000.d3"
    if meta.exists():
        rec = read(meta)
        ensure(rec["fingerprint"] == fp and rec["seed"] == cfg.seed, "old offline settings")
        for k, expected in rec["models"].items():
            ensure(digest(store / f"model_{k}.d3") == expected, "bad offline snapshot")
        return final, rec["returns"]
    store.mkdir(parents=True, exist_ok=True)
    dataset = build_transition_dataset(data, "author_shift")
    prefix = [float(x) for x in episode_returns(dataset)]
    np.testing.assert_array_equal(prefix, -np.asarray(data.episode_lengths))
    ensure(dataset.transition_count == len(data.actions) and dataset.dataset_info.action_size == 3,
           "transition count or actions")
    for episode, end in zip(dataset.episodes, np.cumsum(data.episode_lengths)):
        sel = slice(end-len(episode.observations), end)
        np.testing.assert_array_equal(episode.observations, data.next_observations[sel])
        np.testing.assert_array_equal(episode.actions.flatten(), data.actions[sel])
    seed_everything(cfg.seed)
    model = double_dqn_config(cfg, 200).create(device=DEVICE)
    marks = {}

    def save_at_epoch(agent, epoch, step):
        if step in (1000, 3000):
            ensure(agent.grad_step == step and agent.impl.device == DEVICE, "training device or step")
            path = store / f"model_{step}.d3"
            snapshot(path, agent)
            verify_model(agent, initial_state(path), step)
            marks[str(step)] = digest(path)

    model.fit(dataset, n_steps=3000, n_steps_per_epoch=200, epoch_callback=save_at_epoch,
              logger_adapter=NoopAdapterFactory(), show_progress=False)
    ensure(len(marks) == 2, "missing offline snapshots")
    save(meta, dict(seed=cfg.seed, fingerprint=fp, models=marks, returns=prefix, batch=cfg.batch_size,
                    gamma=cfg.gamma, lr=cfg.learning_rate, updates=3000, interval=200,
                    transitions=len(data.actions), pretrain_seed_reset_after_data_construction=True))
    return final, prefix


def prepare(arm, seed, total, limit):
    data, cfg, fp = settings(arm, seed, limit)
    parent = train_dir(arm, seed, limit)
    path, prefix = pretrain(parent, data, cfg, fp)
    cfg.seed = seed + OFFSET
    root = parent / f"b{total}"
    config = dict(arm=arm, seed=seed, online_seed=cfg.seed, online_blocks=total,
                  target_update_interval=200, transition_limit=limit)
    fp.update(initial_sha256=digest(path), offline_sha256=digest(parent / "offline/provenance.json"))
    if total == 1000:
        previous = parent / "b290"
        old = read(previous / "provenance.json")
        completed = read(previous / "progress.json")
        ensure(completed["status"] == "complete" and completed["completed"] == 290 and
               completed["checkpoint_sha256"] == digest(previous / "checkpoint.pkl") and
               old["fingerprint"] == fp and old["config"] == dict(config, online_blocks=290),
               "expected completed first 290 blocks")
        fp["parent"] = completed["checkpoint_sha256"]
    if (root / "checkpoint.pkl").is_file():
        return root, load_checkpoint(root / "checkpoint.pkl", config, fp), cfg
    (root / "models").mkdir(parents=True, exist_ok=True)
    if total == 290:
        seed_everything(cfg.seed)
        envs = make_env_pair(cfg, cfg.seed)
        envs[0].action_space.seed(cfg.seed)
        start = rng_signature(envs)
        model = double_dqn_config(cfg, 200).create(device=DEVICE)
        model.build_with_env(envs[0])
        reload_offline(model, path)
        seed_everything(cfg.seed)
        ensure(rng_signature(envs) == start, "restoring weights changed RNG")
        replay = new_buffer(envs[0], cfg)
        ensure(replay.transition_count == 0, "initial replay buffer must be empty")
        original = read(location("llm", seed, 1) / "provenance.json")
        ensure(original["start_rng"] == start and original["ready_rng"] == rng_signature(envs),
               "online RNG differs from original 7B baseline")
        state = dict(model=model, envs=envs, buffer=replay, initial_returns=prefix, rewards=[])
    else:
        state = load_checkpoint(previous / "checkpoint.pkl", old["config"], old["fingerprint"])
        model, envs, replay = state["model"], state["envs"], state["buffer"]
        verify_model(model, initial_state(previous / "models/b290.d3"), completed["grad_step"])
        ensure(len(state["rewards"]) == 290 and replay.transition_count > 0, "continuation lost history")
        start = rng_signature(envs)
    state.update(config=config, fingerprint=fp)
    ensure(model.impl.device == DEVICE and model.config.target_update_interval == 200,
           "online device or target interval")
    initial = root / f"models/b{len(state['rewards'])}.d3"
    snapshot(initial, model)
    save(root / "provenance.json", dict(config=config, fingerprint=fp, start_step=model.grad_step,
         start_rng=start, ready_rng=rng_signature(envs), buffer_count=replay.transition_count,
         start_model_sha256=digest(initial), initial_returns=prefix))
    publish(root, state, "running")
    return root, state, cfg


def run(arm, seed, total=290, limit=0, stop=None):
    path, state, cfg = prepare(arm, seed, total, limit)
    try:
        rewards = state["rewards"]
        target = min(stop or total, total)
        if len(rewards) == total:
            rec = read(path / "progress.json")
            if rec["status"] != "complete":
                publish(path, state, "complete")
                rec = read(path / "progress.json")
            ensure(digest(path / "checkpoint.pkl") == rec["checkpoint_sha256"] and
                   digest(path / "curve.csv") == rec["curve_sha256"] and
                   digest(path / f"models/b{total}.d3") == rec["model_sha256"], "bad saved run")
            print("verified", arm, seed, total, flush=True)
            return
        ensure(target >= len(rewards), "stop behind current checkpoint")
        for i in range(len(rewards)+1, target+1):
            reward = block(state["model"], state["envs"], state["buffer"], cfg)
            ensure(-200 <= reward <= -1, "invalid return")
            rewards.append(float(reward))
            if i in STEPS or i in EXTRA:
                snapshot(path / f"models/b{i}.d3", state["model"])
            if i == target or i in (1, 10) or i % 50 == 0:
                ensure(state["model"].grad_step == 3000 + max(0, i*200-258), "update schedule")
                status = "complete" if i == total else ("paused" if i == target else "running")
                publish(path, state, status)
                print(arm, seed, i, str(status), round(float(np.mean(rewards)), 2), flush=True)
    finally:
        for env in state["envs"]:
            env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("seed", type=int, choices=SEEDS)
    ap.add_argument("--total", type=int, default=290, choices=(290, 1000))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stop", type=int)
    args = ap.parse_args()
    run(args.arm, args.seed, args.total, args.limit, args.stop)
