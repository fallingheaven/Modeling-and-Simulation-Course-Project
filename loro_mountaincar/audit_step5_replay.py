"""Check the last FIFO from 15 controlled and 10 standard-source DDQN runs.

These are the online buffers, not the offline author-shift datasets. The audit
never writes to the models or changes the original writer/transition semantics.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from compare_step4_gpu import CONTROL, RESULTS
from experiment_state import atomic_csv, atomic_json, load_checkpoint
from run_step5_boundary import (ARMS, BLOCKS, DEVICE, ROOT, SEED, SEEDS, check, initial_state,
                                read, sha, source, verify_model)
from step5_metrics import SUMMARY

OUT = SUMMARY / "replay"


def expected_step(states, actions):
    x, v = np.asarray(states, dtype=float).T
    v = np.clip(v + .001*(np.asarray(actions, dtype=int)-1) - .0025*np.cos(3*x), -.07, .07)
    x = np.clip(x + v, -1.2, .6)
    v[(x == -1.2) & (v < 0)] = 0.
    return np.column_stack((x,v)), (x >= .5) & (v >= 0.)


def unpack(buffer):
    # Use the same transition picker as the trainer. Iterating a deque in order
    # avoids a costly positional lookup per observation.
    n = buffer.transition_count
    check(n == 100000 and type(buffer.transition_picker).__name__ == "BasicTransitionPicker",
          "unexpected replay")
    x, y = np.empty((n,2),"float32"), np.empty((n,2),"float32")
    actions, done, idx = np.empty(n,"int64"), np.empty(n,bool), np.empty(n,int)
    for i, (episode,t) in enumerate(buffer.buffer._transitions):
        item = buffer.transition_picker(episode, t)
        check(item.interval == 1 and item.reward.item() == -1, "reward/step")
        x[i], y[i] = item.observation, item.next_observation
        actions[i], done[i], idx[i] = item.action.item(), bool(item.terminal), t
    check(np.isin(actions,[0,1,2]).all() and not y[done].any(), "invalid action/terminal")
    return x, y, actions, done, idx


@torch.no_grad()
def td(model, states, nxt, actions, done):
    modules = model.impl.modules
    modules.q_funcs.eval()
    modules.targ_q_funcs.eval()
    x, y = [torch.as_tensor(z, device=DEVICE) for z in (states,nxt)]
    q = modules.q_funcs[0](x).q_value
    best = modules.q_funcs[0](y).q_value.argmax(1)
    future = modules.targ_q_funcs[0](y).q_value
    ids = torch.arange(len(x), device=DEVICE)
    qa = q[ids,torch.as_tensor(actions, device=DEVICE)].cpu().numpy()
    target = -1. + .99 * future[ids,best].cpu().numpy() * (~done)
    check(np.isfinite(qa).all() and np.isfinite(target).all(), "nonfinite Q")
    check((target[done] == -1.).all(), "terminal target")
    return qa, target


def verify(path, meta, arm, seed, stage):
    check(meta["online_blocks"] == BLOCKS and meta["config"]["gamma"] == .99, "budget")
    state = load_checkpoint(path / "checkpoint.pkl", meta["config"], meta["fingerprint"])
    model = state["model"]
    try:
        check(sha(path / "models/round_01.d3") == meta["model_sha256"], "archived model")
        verify_model(model, initial_state(path / "models/round_01.d3"), model.grad_step)
        x, y, a, done, idx = unpack(state["buffer"])
        expected, goal = expected_step(x, a)
        mismatched = np.max(np.abs(expected-y), axis=1) > 2e-7
        bad = (~done & mismatched) | (done != goal)
        qa, target = td(model,x,y,a,done)
        error = np.abs(target-qa)
        info = dict(arm=arm, seed=seed, transition=stage)
        positions = np.flatnonzero(bad)
        issues = pd.DataFrame(dict(i=positions, t=idx[bad], position=x[bad,0], velocity=x[bad,1],
                                  action=a[bad], expected_x=expected[bad,0], expected_v=expected[bad,1],
                                  recorded_x=y[bad,0], recorded_v=y[bad,1], goal=goal[bad],
                                  terminated=done[bad])).assign(**info)
        result = dict(**info, transitions=len(x), terminals=done.sum(), mismatches=bad.sum(),
                      wrong_terminal=(goal != done).sum(), positive=np.mean(qa>0),
                      median_q=np.median(qa), median_abs_td=np.median(error), mean_abs_td=error.mean(),
                      p95_abs_td=np.quantile(error,.95), abs_td_above_1=np.mean(error > 1),
                      terminal_median_q=np.median(qa[done]) if done.any() else None,
                      terminal_median_abs_td=np.median(error[done]) if done.any() else None,
                      model_sha256=meta["model_sha256"], checkpoint_sha256=sha(path / "checkpoint.pkl"))
        return result, issues
    finally:
        for env in state["envs"]:
            env.close()


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    rows, errors = [], []
    for seed in SEEDS:
        for arm in ARMS:
            origin, meta, _ = source(arm, seed)
            for stage in ["author_shift"] + (["standard"] if arm != "policy" else []):
                if stage == "standard":
                    base = CONTROL if seed == SEED else RESULTS / "gpu_transition_ablation_controlled_5seed"
                    path = base / f"{arm}_standard__seed{seed}"
                    meta = read(path / "metadata.json")
                else:
                    path = origin
                check(meta["fingerprint"]["transition_format"] == stage, "format")
                row, faults = verify(path, meta, arm, seed, stage)
                print(seed, arm, stage, row["terminals"], row["mismatches"], round(row["median_q"], 2))
                rows.append(row)
                errors.append(faults)
    atomic_csv(OUT / "models.csv", pd.DataFrame(rows))
    atomic_csv(OUT / "mismatches.csv", pd.concat(errors,ignore_index=True))
    paths = ["dataset/writers.py", "dataset/transition_pickers.py", "algos/qlearning/base.py",
             "algos/qlearning/torch/dqn_impl.py", "models/torch/q_functions/mean_q_function.py"]
    atomic_json(OUT / "audit.json", dict(models=len(rows), records=sum(r["transitions"] for r in rows),
        mismatches=sum(len(df) for df in errors), script=sha(Path(__file__)),
        d3rlpy={name:sha(ROOT / ".runs/gpu_deps/d3rlpy" / name) for name in paths}))


if __name__ == "__main__":
    main()
