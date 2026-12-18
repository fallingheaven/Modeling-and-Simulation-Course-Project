"""Match the 2,000-transition mix200 replay with archived non-LLM data."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from d3rlpy.dataset import Episode

from dataset_utils import load_mdp_dataset, transition_corpus_sha256
from experiment_state import atomic_json, load_checkpoint, save_checkpoint
from launch_step5 import LOG, execute
from run_gpu_ablation import prepare_transition_data
from run_step5_boundary import (BASE, DEVICE, ROOT, SEED, SEEDS, check, enforce_environment,
                                initial_state, new_buffer, read, rng_signature, sha, source, verify_model)
from run_step5_controls import folder, fresh, save
from run_step5_short import block, snapshot
from train import ExperimentConfig, OFFICIAL_DATA

ARMS = ("random","policy")
N = 1000


def dest(arm,seed):
    return BASE / "mix_sources" / f"mix_{arm}_{seed}"


def jobs():
    for seed in SEEDS:
        for arm in ARMS:
            yield ROOT/"run_step5_mix_sources.py",(arm,seed),dest(arm,seed)


def episodes_for(arm,seed):
    _,meta,cfg = source(arm,seed)
    data,returns,corpus = prepare_transition_data(cfg,cfg.method,SEED,resume=True)
    digest = transition_corpus_sha256(corpus)
    check(digest==meta["fingerprint"]["transition_corpus_sha256"],"archive data mismatch")
    check(corpus.episode_lengths==[200]*10 and list(returns)==[-200.]*10,"length or return")
    original = load_mdp_dataset(ROOT/OFFICIAL_DATA).episodes[:10]
    episodes,h = [],hashlib.sha256()
    for i,(e,ref) in enumerate(zip(data.episodes,original)):
        check(e.terminated and ref.terminated,"terminal rule")
        # Store -1 in the same float64 representation as the original Qwen file.
        ep = Episode(observations=e.observations,actions=e.actions,
                     rewards=e.rewards.astype(ref.rewards.dtype),terminated=True)
        ix = slice(i*200,(i+1)*200)
        for key,expected in [("observations",corpus.next_observations[ix]),("actions",corpus.actions[ix]),
                             ("rewards",corpus.rewards[ix])]:
            arr,other = getattr(ep,key),getattr(ref,key)
            check(arr.shape==other.shape and arr.dtype==other.dtype,"array format")
            np.testing.assert_array_equal(arr.ravel(),expected.ravel())
            if arm=="llm":
                np.testing.assert_array_equal(arr,other)
            h.update(arr.tobytes())
        episodes.append(ep)
    check(len(episodes)==10,"episodes")
    return episodes,digest,h.hexdigest()


def prepare(arm,seed):
    check(arm in ARMS and seed in SEEDS,"arm or seed")
    out = dest(arm,seed)
    cfg = ExperimentConfig(method="loro-mix",device="cuda",seed=seed,pretrain_steps=0,
                           online_target_update_interval=200,runs=1)
    episodes,corpus,replay_hash = episodes_for(arm,seed)
    ref = folder("mix200",seed)
    anchor = read(ref/"provenance.json")
    check(read(ref/"progress.json")["status"]=="complete" and
          anchor["initial_model_sha256"]==sha(ref/"models/b0.d3"),"reference")
    config = dict(arm="mix_"+arm,seed=seed,blocks=N,target_update_interval=200,
                  transition_format="author_shift",pretrain_steps=0)
    fp = dict(**enforce_environment(cfg),runner=sha(Path(__file__)),resolved_device=DEVICE,
              boundary_lib=sha(ROOT/"run_step5_boundary.py"),short_lib=sha(ROOT/"run_step5_short.py"),
              mix_lib=sha(ROOT/"run_step5_controls.py"),corpus_sha256=corpus,
              replay_sha256=replay_hash,reference=sha(ref/"provenance.json"))
    if (out/"checkpoint.pkl").exists():
        return out,load_checkpoint(out/"checkpoint.pkl",config,fp),cfg
    check(not out.exists() or not any(out.iterdir()),"unexpected partial run")
    model,envs = fresh(cfg)
    verify_model(model,initial_state(ref/"models/b0.d3"),0)
    check(model.config.target_update_interval==200 and not model.impl.modules.optim.state,"init")
    replay = new_buffer(envs[0],cfg)
    for ep in episodes:
        replay.append_episode(ep)
    rng = rng_signature(envs)
    check(rng==anchor["initial_rng_sha256"] and replay.transition_count==anchor["buffer_count"]==2000,
          "unmatched RNG or buffer")
    (out/"models").mkdir(parents=True)
    init = out/"models/b0.d3"
    snapshot(init,model)
    atomic_json(out/"provenance.json",dict(config=config,fingerprint=fp,start_step=0,
        initial_model_sha256=sha(init),initial_rng_sha256=rng,buffer_count=replay.transition_count,
        reference_model_sha256=anchor["initial_model_sha256"],optimizer_empty=True))
    state = dict(config=config,fingerprint=fp,model=model,envs=envs,buffer=replay,
                 initial_returns=[],rewards=[])
    save_checkpoint(out/"checkpoint.pkl",state)
    return out,state,cfg


def run(arm,seed,stop=None):
    out,state,cfg = prepare(arm,seed)
    try:
        n = len(state["rewards"])
        if n==N:
            if read(out/"progress.json")["status"]!="complete":
                save(out,state,"complete")
            return
        target = min(N,stop or N)
        check(target>n,"stop behind checkpoint")
        save(out,state,"running")
        for i in range(n+1,target+1):
            r = block(state["model"],state["envs"],state["buffer"],cfg)
            state["rewards"].append(r)
            check(state["model"].grad_step==200*i,"mix updates")
            if i in (1,10,50,100,200,290,300,500,N):
                snapshot(out/f"models/b{i}.d3",state["model"])
            if i in (1,290,target) or i%50==0:
                save(out,state,"complete" if i==N else "paused" if i==target else "running")
    finally:
        for env in state["envs"]:
            env.close()


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm",choices=[*ARMS,"batch"])
    p.add_argument("seed",type=int,choices=SEEDS,nargs="?")
    p.add_argument("--stop",type=int)
    p.add_argument("--workers",type=int,choices=range(1,5),default=3)
    a=p.parse_args()
    if a.arm=="batch":
        check(a.seed is None and a.stop is None,"batch arguments")
        LOG.mkdir(parents=True,exist_ok=True)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            results=[pool.submit(execute,j) for j in jobs()]
            for result in results:
                result.result()
    else:
        run(a.arm,a.seed,a.stop)
