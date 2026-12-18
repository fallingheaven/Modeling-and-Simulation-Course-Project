"""Select existing 7B and random checkpoints, fitting only new 20-episode sets."""
from pathlib import Path

import numpy as np
from d3rlpy.logging import NoopAdapterFactory

from analyze_step5_features import logs, model_steps
from audit_step6_cache import load_corpus, subset
from dataset_utils import build_transition_dataset, episode_returns, transition_corpus_sha256
from experiment_state import atomic_json
from prepare_step6 import offline_dir
from run_step5_boundary import (DEVICE, ROOT, SEED, SEEDS, check, enforce_environment,
                                initial_state, read, sha, source)
from run_step5_short import snapshot
from train import (ExperimentConfig, collect_random_transition_corpus, double_dqn_config,
                   seed_everything)

BASE = ROOT / "results/step7_gpu251"
DATASETS = {("7b",10):(1000,3000), ("7b",20):(1000,3000),
            ("random",10):(1000,), ("random",20):(1000,)}
GRID = [(name,n,step) for (name,n),steps in DATASETS.items() for step in steps]


def record_path(name,n,seed):
    check((name,n) in DATASETS and seed in SEEDS, "unselected source")
    if name == "7b" and seed == SEED:
        return offline_dir(name,n) / "provenance.json"
    return BASE / "pretraining" / f"{name}_{n}_{seed}" / "provenance.json"


def corpus_for(name,n,seed):
    if name == "7b":
        return load_corpus(name,n)
    check(name=="random","source")
    cfg = ExperimentConfig(device="cuda",seed=seed,pretrain_episodes=n)
    corpus, score = collect_random_transition_corpus(cfg,seed,n)
    check(corpus.episode_lengths==[200]*n and list(score)==[-200]*n,"random length")
    return corpus


def load_record(item,seed):
    check(item in GRID and seed in SEEDS, "unselected model")
    name,n,step = item
    record = read(record_path(name,n,seed))
    fp = record["fingerprint"]
    runner = "prepare_step6.py" if name=="7b" and seed==SEED else "prepare_step7.py"
    check((record["size"],record["episodes"],record["seed"])==(name,n,seed) and
          record["interval"]==200 and record["batch"]==256 and record["gamma"]==.99 and
          record["lr"]==5e-5 and record["pretrain_seed_reset_after_data_construction"] and
          record["transitions"]==n*200 and record["returns"]==[-200.]*n, "pretraining protocol")
    check(fp["transition_format"]=="author_shift" and fp["resolved_device"]==DEVICE and
          fp["runner"]==sha(ROOT/runner) and fp["data_source"]==sha(ROOT/"audit_step6_cache.py"),
          "source code mismatch")
    ref = record["models"][str(step)]
    path = ROOT / ref["path"]
    check(sha(path)==ref["sha256"] and model_steps(initial_state(path))==step,"model mismatch")
    return path,record


def prepare(name,n,seed):
    steps = DATASETS[name,n]
    meta = record_path(name,n,seed)
    out = meta.parent
    cfg = ExperimentConfig(method="llm-author-shift" if name=="7b" else "random-author-shift",
                           device="cuda",seed=seed,pretrain_episodes=n,pretrain_steps=max(steps))
    original, prior, _ = source("llm" if name=="7b" else "random",seed)
    corpus = corpus_for(name,n,seed)
    check(transition_corpus_sha256(subset(corpus,10))==prior["fingerprint"]["transition_corpus_sha256"],
          "original first ten trajectories differ")
    expected = transition_corpus_sha256(corpus)
    fp = dict(**enforce_environment(cfg),resolved_device=DEVICE,runner=sha(Path(__file__)),
              transition_format="author_shift",transition_corpus_sha256=expected,
              data_source=sha(ROOT/"audit_step6_cache.py"))
    if meta.exists():
        for step in steps:
            _,record = load_record((name,n,step),seed)
            check(record["fingerprint"]["transition_corpus_sha256"]==expected,"archived corpus")
            if name!="7b" or seed!=SEED:
                check(record["fingerprint"]==fp,"pretraining environment")
        print("Verified",name,n,seed,flush=True)
        return
    check(name!="7b" or seed!=SEED,"missing Step 6 record")
    check(not out.exists() or not any(out.iterdir()), "unexpected partial pretraining")
    data = build_transition_dataset(corpus,"author_shift")
    returns = episode_returns(data)
    np.testing.assert_array_equal(returns,[-200.]*n)
    check(data.transition_count==n*200,"transition count")
    out.mkdir(parents=True,exist_ok=True)
    if n==10:
        log,_ = logs(original)
        paths = {k:(original/"models/initial.d3" if k==3000 else log/f"model_{k}.d3")
                 for k in steps}
    else:
        paths = {k:out/f"model_{k}.d3" for k in steps}
        seed_everything(seed)
        model = double_dqn_config(cfg,200).create(device=DEVICE)

        def save(model,epoch,step):
            if step in paths:
                check(model.impl.device==DEVICE and model.grad_step==step,"optimizer updates")
                snapshot(paths[step],model)

        model.fit(data,n_steps=max(steps),n_steps_per_epoch=200,epoch_callback=save,
                  logger_adapter=NoopAdapterFactory(),show_progress=False)
    saved = {}
    for k,p in paths.items():
        check(model_steps(initial_state(p))==k,"offline Adam state")
        saved[str(k)] = dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p))
    atomic_json(meta,dict(size=name,episodes=n,seed=seed,models=saved,reused=n==10,
                fingerprint=fp,transitions=data.transition_count,returns=list(map(float,returns)),
                interval=200,batch=256,gamma=.99,lr=5e-5,
                pretrain_seed_reset_after_data_construction=True))
    print("Reused" if n==10 else "Created",name,n,seed,flush=True)


if __name__=="__main__":
    for seed in SEEDS:
        for name,n in DATASETS:
            prepare(name,n,seed)
