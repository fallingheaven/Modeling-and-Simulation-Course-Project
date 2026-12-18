"""Step 7 seed confirmation. Reuse all selected earlier windows, never write to them."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from experiment_state import atomic_json, load_checkpoint, save_checkpoint
from launch_step5 import LOG, execute
from prepare_step7 import BASE, GRID, load_record, record_path
from run_step5_boundary import (DEVICE, ROOT, SEED, SEEDS, check, enforce_environment,
                                initial_state, new_buffer, read, rng_signature, sha, verify_model)
from run_step5_short import OFFSET, block, location, publish, snapshot
from run_step6_matrix import REUSED, cell_dir, tag
from train import ExperimentConfig, double_dqn_config, make_env_pair, seed_everything


def reused(item,seed):
    return item==REUSED or (item[0]=="7b" and seed==SEED)


def path_for(item,seed,k):
    check(item in GRID and seed in SEEDS and k in range(1,6),"unselected window")
    if item==REUSED:
        return location("llm",seed,k)
    if reused(item,seed):
        return cell_dir(item,k)
    return BASE/"local"/f"{tag(*item)}_{seed}"/f"r{k}_main"


def jobs():
    for seed in SEEDS:
        for item in GRID:
            if not reused(item,seed):
                yield ROOT/"run_step7_confirmation.py",(tag(*item),seed),path_for(item,seed,5)


def prepare(item,seed,k):
    check(not reused(item,seed),"selected window already exists in Steps 5/6")
    out = path_for(item,seed,k)
    name,n,step = item
    src,info = load_record(item,seed)
    cfg = ExperimentConfig(method="llm-author-shift" if name=="7b" else "random-author-shift",
                           device="cuda",seed=seed+OFFSET,episodes=300,pretrain_steps=step,
                           pretrain_episodes=n)
    config = dict(arm=tag(*item),size=name,episodes=n,offline_steps=step,seed=seed,
                  online_seed=cfg.seed,segment=k,mode="main",online_blocks=300-n,
                  target_update_interval=200)
    fp = dict(**enforce_environment(cfg),runner=sha(Path(__file__)),resolved_device=DEVICE,
              boundary_lib=sha(ROOT/"run_step5_boundary.py"),short_lib=sha(ROOT/"run_step5_short.py"),
              prepare_lib=sha(ROOT/"prepare_step7.py"),
              offline_record_sha256=sha(record_path(name,n,seed)),initial_sha256=sha(src))
    if k>1:
        prev = path_for(item,seed,k-1)
        old = read(prev/"provenance.json")
        p = read(prev/"progress.json")
        fp["parent_sha256"] = sha(prev/"checkpoint.pkl")
        check(p["status"]=="complete" and p["completed"]==300-n and
              old["config"]==dict(config,segment=k-1) and fp["parent_sha256"]==p["checkpoint_sha256"] and
              all(old["fingerprint"][key]==val for key,val in fp.items() if key!="parent_sha256"),
              "incompatible parent")
    if (out/"checkpoint.pkl").exists():
        return out,load_checkpoint(out/"checkpoint.pkl",config,fp),cfg
    check(not out.exists() or not any(out.iterdir()),"unexpected partial window")
    (out/"models").mkdir(parents=True)
    if k==1:
        seed_everything(cfg.seed)
        envs = make_env_pair(cfg,cfg.seed)
        envs[0].action_space.seed(cfg.seed)
        before = rng_signature(envs)
        model = double_dqn_config(cfg,200).create(device=DEVICE)
        model.build_with_env(envs[0])
        weights = initial_state(src)
        for key in ("q_funcs","targ_q_funcs","optim"):
            getattr(model.impl.modules,key).load_state_dict(weights[key])
        model._grad_step = step
        verify_model(model,weights,step)
        seed_everything(cfg.seed)
        check(before==rng_signature(envs),"RNG changed during restore")
    else:
        prior = load_checkpoint(prev/"checkpoint.pkl",old["config"],old["fingerprint"])
        envs,model = prior["envs"],prior["model"]
        before = rng_signature(envs)
        parent_model = prev/f"models/b{300-n}.d3"
        check(p["model_sha256"]==sha(parent_model),"previous weights")
        verify_model(model,initial_state(parent_model),p["grad_step"])
    replay = new_buffer(envs[0],cfg)
    check(model.config.target_update_interval==200 and model.impl.device==DEVICE and
          not replay.transition_count,"model or FIFO")
    ready = rng_signature(envs)
    if k==1:
        anchor = read(location("llm",seed,1)/"provenance.json")
        check(ready==anchor["ready_rng"],"unmatched online start")
    start = out/"models/b0.d3"
    snapshot(start,model)
    atomic_json(out/"provenance.json",dict(config=config,fingerprint=fp,start_step=model.grad_step,
                initial_returns=info["returns"],buffer_count=0,start_rng=before,ready_rng=ready,
                start_model_sha256=sha(start)))
    state = dict(config=config,fingerprint=fp,model=model,envs=envs,buffer=replay,
                 initial_returns=info["returns"],rewards=[])
    save_checkpoint(out/"checkpoint.pkl",state)
    return out,state,cfg


def run(item,seed,k,stop=None):
    out,state,cfg = prepare(item,seed,k)
    try:
        total = state["config"]["online_blocks"]
        current = len(state["rewards"])
        if current==total:
            if read(out/"progress.json")["status"]!="complete":
                publish(out,state,"complete")
            return
        end = min(stop or total,total)
        check(end>current,"stop behind checkpoint")
        publish(out,state,"running")
        for j in range(current+1,end+1):
            state["rewards"].append(block(state["model"],state["envs"],state["buffer"],cfg))
            if j in (1,10,50,100,200,270,total):
                snapshot(out/f"models/b{j}.d3",state["model"])
            if j in (1,270,end) or j%50==0:
                publish(out,state,"complete" if j==total else "paused" if j==end else "running")
    finally:
        for env in state["envs"]:
            env.close()


def dispatch(workers,offset=0,limit=None):
    chosen = list(jobs())[offset:][:limit]
    LOG.mkdir(parents=True,exist_ok=True)
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {pool.submit(execute,job):job[1] for job in chosen}
        for task in as_completed(active):
            try:
                task.result()
            except Exception as e:
                print("FAILED",active[task],e,flush=True)
                failed.append(active[task])
    check(not failed,f"incomplete runs: {failed}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cell",choices=["batch"]+[tag(*x) for x in GRID if x!=REUSED])
    p.add_argument("seed",type=int,choices=SEEDS,nargs="?")
    p.add_argument("--workers",type=int,choices=range(1,7),default=3)
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--limit",type=int)
    p.add_argument("--stop",type=int)
    a=p.parse_args()
    if a.cell=="batch":
        check(a.seed is None and a.stop is None,"batch arguments")
        dispatch(a.workers,a.offset,a.limit)
    else:
        item=next(x for x in GRID if tag(*x)==a.cell)
        check(a.seed in SEEDS and not reused(item,a.seed),"seed absent or already covered")
        for k in range(1,2 if a.stop else 6):
            run(item,a.seed,k,a.stop)
