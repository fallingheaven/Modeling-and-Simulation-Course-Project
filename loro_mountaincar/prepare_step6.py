"""Prepare six nonoverlapping offline datasets once, reusing archived 7B/10."""
from pathlib import Path

import numpy as np
from d3rlpy.logging import NoopAdapterFactory

from analyze_step5_features import logs, model_steps
from audit_step6_cache import BASE, load_corpus
from dataset_utils import (TransitionCorpus, build_transition_dataset,
                           episode_returns, transition_corpus_sha256)
from experiment_state import atomic_json
from run_step5_boundary import (DEVICE, ROOT, SEED, check, enforce_environment,
                                initial_state, read, sha, source)
from run_step5_short import snapshot
from train import ExperimentConfig, double_dqn_config, seed_everything

DATASETS = [(size, n) for size in ("7b", "32b") for n in [10,20,30]] + [("7bcut",10)]
STEPS = [1000,3000]


def corpus_for(size, n):
    check((size, n) in DATASETS, "unsupported dataset")
    if size != "7bcut":
        return load_corpus(size,n)
    source_data = load_corpus("7b", 10)
    reference = load_corpus("32b", 10)
    check(source_data.episode_lengths == [200]*10 and reference.episode_lengths == [100]*10,
          "record lengths")
    ix = np.arange(2000).reshape(10,200)[:,:100].flatten()
    clipped = {key:x[ix] for key,x in vars(source_data).items()}
    clipped["terminals"][99::100] = 1.
    corpus = TransitionCorpus(**clipped)
    np.testing.assert_array_equal(corpus.observations[::100], reference.observations[::100])
    check(corpus.episode_lengths == reference.episode_lengths, "matched starts")
    return corpus


def offline_dir(size,n):
    return BASE / "pretraining" / f"{size}_{n}"


def init_file(size,n,step):
    info = read(offline_dir(size,n) / "provenance.json")
    path = ROOT / info["models"][str(step)]["path"]
    check(sha(path) == info["models"][str(step)]["sha256"], "weight digest")
    check(model_steps(initial_state(path)) == step, "offline step")
    return path


def prepare(size,n):
    out = offline_dir(size,n)
    corpus = corpus_for(size,n)
    cfg = ExperimentConfig(method="llm-author-shift", seed=SEED, device="cuda",
                           pretrain_steps=3000, pretrain_episodes=n)
    fp = dict(**enforce_environment(cfg), runner=sha(Path(__file__)),
              resolved_device=DEVICE, transition_format="author_shift",
              transition_corpus_sha256=transition_corpus_sha256(corpus),
              data_source=sha(ROOT / "audit_step6_cache.py"))
    if (out / "provenance.json").exists():
        info = read(out / "provenance.json")
        check(info["fingerprint"] == fp and info["size"] == size and info["episodes"] == n,
              "incompatible archive")
        for step in STEPS:
            init_file(size,n,step)
        print("verified",out.name)
        return
    check(not out.exists() or not any(out.iterdir()), "existing unfinished offline source")
    data = build_transition_dataset(corpus, "author_shift")
    returns = episode_returns(data)
    np.testing.assert_array_equal(returns, -np.array(corpus.episode_lengths))
    check(data.transition_count == len(corpus.actions), "offline count")
    out.mkdir(parents=True, exist_ok=True)
    reuse = (size,n) == ("7b",10)
    if reuse:
        orig, meta, _ = source("llm", SEED)
        check(fp["transition_corpus_sha256"] == meta["fingerprint"]["transition_corpus_sha256"],
              "7B archive corpus mismatch")
        log, _ = logs(orig)
        paths = {1000: log / "model_1000.d3", 3000: orig / "models/initial.d3"}
    else:
        paths = {step: out / f"model_{step}.d3" for step in STEPS}
        seed_everything(SEED)
        model = double_dqn_config(cfg, 200).create(device=DEVICE)
        def save(model, epoch, step):
            if step in paths:
                check(model.grad_step == step and model.impl.device == DEVICE, "pretrain budget")
                snapshot(paths[step], model)
        model.fit(data, n_steps=3000, n_steps_per_epoch=200, epoch_callback=save,
                  logger_adapter=NoopAdapterFactory(), show_progress=False)
    records = {}
    for step, path in paths.items():
        check(model_steps(initial_state(path)) == step, "offline Adam count")
        records[str(step)] = dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path))
    atomic_json(out / "provenance.json", dict(size=size, episodes=n, seed=SEED,
                models=records, reused=reuse, fingerprint=fp, transitions=len(corpus.actions),
                returns=returns, interval=200, batch=256, gamma=.99, lr=5e-5,
                pretrain_seed_reset_after_data_construction=True))
    print("reused" if reuse else "created", size, n, len(corpus.actions))


if __name__ == "__main__":
    for dataset in DATASETS:
        prepare(*dataset)
