"""Physics checks and pre-specified summaries for the optimizer and rollout study.

Only requires NumPy. Direction means the sign of velocity BEFORE acting.
For early finishes, the first 100 steps stop at termination.
"""
from collections import defaultdict
from math import cos
from statistics import mean, median

import numpy as np

N_EVAL = 64
HORIZON = 200
EARLY = 100
SEED0 = 100000
SEEDS = np.arange(SEED0, SEED0 + N_EVAL)
INITIAL = np.array([np.random.default_rng(int(s)).uniform(-.6, -.4) for s in SEEDS])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_physics(track):
    """Reintegrate independently using Python's scalar cosine as in Gymnasium 0.29.1.

    Keep float64 dynamics internally and compare every published float32 observation,
    including the last transition. A timeout and a goal on step 200 are distinct.
    """
    obs, a, T, goal = (track[k] for k in ("states", "actions", "steps", "success"))
    np.testing.assert_array_equal(track["starts"], SEEDS)
    require(obs.shape == (N_EVAL,HORIZON+1,2) and obs.dtype == np.float32, "shape or dtype")
    require(a.shape == (N_EVAL,HORIZON) and a.dtype == np.int8, "bad actions")
    require(T.shape == goal.shape == (N_EVAL,) and np.all((T >= 1) & (T <= HORIZON)), "horizon")
    require(np.all((T == HORIZON) | goal), "truncated early")
    valid = np.arange(HORIZON)[None,:] < T[:,None]
    require(np.all((a[valid] >= 0) & (a[valid] <= 2)) and np.all(a[~valid] == -1), "action padding")
    x = INITIAL.copy()
    v = np.zeros_like(x)
    ref = np.full_like(obs, np.nan)
    ref[:,0,0], ref[:,0,1] = x, v
    ended = np.zeros_like(valid)
    # The operation order matches the environment, including the left-wall reset.
    for t in range(int(T.max())):
        gravity = np.fromiter((cos(z) for z in (3*x).tolist()), dtype=np.float64, count=N_EVAL)
        v += (a[:,t].astype(float) - 1) * .001 + gravity * (-.0025)
        np.clip(v, -.07, .07, out=v)
        x += v
        np.clip(x, -1.2, .6, out=x)
        v[(x == -1.2) & (v < 0)] = 0.
        ref[:,t+1,0], ref[:,t+1,1] = x, v
        ended[:,t] = (x >= .5) & (v >= 0)
    ref[:,1:][~valid] = np.nan
    np.testing.assert_array_equal(obs, ref)
    want = goal[:,None] & (np.arange(1,HORIZON+1) == T[:,None])
    np.testing.assert_array_equal(ended & valid, want)
    return int(T.sum())


def switches(sign):
    """Number of reversals per row after ignoring neutral actions or zero velocity."""
    idx = np.where(sign != 0, np.arange(1,sign.shape[1]+1)[None,:], 0)
    previous = np.maximum.accumulate(idx,axis=1)[:,:-1]
    previous_sign = np.take_along_axis(sign, np.maximum(previous-1,0),axis=1)
    return ((previous > 0) & (sign[:,1:] * previous_sign < 0)).sum(axis=1)


def energy(x,v):
    return v*v/2 + (.0025/3)*np.sin(3*x)


def observations(track):
    """One row per trial. Counts and episode means are kept separate."""
    T = track["steps"]
    n = np.minimum(T, EARLY)
    valid = np.arange(EARLY)[None,:] < n[:,None]
    x, v = track["states"][:,:EARLY+1].astype(float).transpose(2,0,1)
    a = track["actions"][:,:EARLY]
    action = np.where(valid, a-1, 0)
    motion = np.where(valid, np.sign(v[:,:EARLY]), 0).astype(np.int8)
    count = lambda p: (valid & p).sum(axis=1)
    e0 = energy(x[:,0],0.)
    ep = energy(x,v)
    end = (np.arange(len(n)),n)
    gap = energy(.5,0.) - e0
    change = ep[end] - e0
    left = count(a == 0)
    right = count(a == 2)
    # Time (one-based) at which the second distinct push direction first occurs.
    full = track["actions"]
    first_push = lambda action: np.where((full==action).any(axis=1),
                                          (full==action).argmax(axis=1)+1,HORIZON+1)
    second = np.maximum(first_push(0),first_push(2))
    result = dict(eval_seed=track["starts"], steps=T, success=track["success"].astype(int),
                  t100=n, left=left, coast=count(a==1), right=right,
                  both_episode=(second<=T).astype(int), first_both_step=np.where(second<=T,second,0),
                  only_left=(left==n).astype(int), only_right=(right==n).astype(int),
                  both=((left>0) & (right>0)).astype(int), push_switch=switches(action),
                  velocity_turn=switches(motion), moving_left=count(motion<0),
                  moving_right=count(motion>0), left_when_left=count((motion<0) & (a==0)),
                  right_when_right=count((motion>0) & (a==2)), against=count(motion*action<0),
                  coast_moving=count((motion!=0) & (a==1)), start_x=x[:,0],
                  xmin=np.nanmin(x,axis=1), xmax=np.nanmax(x,axis=1),
                  vmax=np.nanmax(np.abs(v),axis=1), delta_energy=change, gain=100*change/gap,
                  peak_gain=100*(np.nanmax(ep,axis=1)-e0)/gap, x_end=x[end], v_end=v[end])
    np.testing.assert_array_equal(result["left"]+result["coast"]+result["right"], n)
    np.testing.assert_array_equal(result["both"], result["push_switch"]>0)
    np.testing.assert_array_equal(result["both"],second<=n)
    np.testing.assert_array_equal(result["moving_left"]+result["moving_right"],
        result["left_when_left"]+result["right_when_right"]+result["against"]+result["coast_moving"])
    return result


TOTAL = ("success","both_episode","only_left","only_right","both","left","coast","right",
         "moving_left","moving_right","left_when_left","right_when_right","against","coast_moving")
AVERAGE = ("steps","t100","push_switch","velocity_turn","xmin","xmax","vmax",
           "delta_energy","gain","peak_gain")


def summarize_trials(trials):
    result = dict(n_trials=len(trials["steps"]))
    for k in TOTAL:
        result[k] = int(np.sum(trials[k]))
    for k in AVERAGE:
        result[k] = float(np.mean(trials[k]))
    nl, nr = result["moving_left"], result["moving_right"]
    ll, rr = result["left_when_left"], result["right_when_right"]
    require(nl > 0 and nr > 0, "missing velocity direction")
    result.update(left_pct=100*ll/nl, right_pct=100*rr/nr,
                  along_pct=100*(ll+rr)/(nl+nr), balanced_pct=50*(ll/nl+rr/nr),
                  success_pct=100*result["success"]/result["n_trials"],
                  both_pct=100*result["both"]/result["n_trials"])
    return result


def group_trials(records):
    out = dict(n_seeds=len(records))
    for k in ("n_trials", *TOTAL):
        out[k] = sum(row[k] for row in records)
    for k in (*AVERAGE,"left_pct","right_pct","along_pct","balanced_pct","success_pct","both_pct"):
        out[k] = mean(row[k] for row in records)
    return out


def groupby(rows, fields):
    result = defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in fields)].append(r)
    for key, members in result.items():
        yield dict(zip(fields,key)), members


def paired_summary(deltas):
    n = len(deltas)
    require(n > 1, "need at least two pairs for leave-one-out")
    d = [float(v) for v in deltas]
    leave = [mean(d[:i]+d[i+1:]) for i in range(n)]
    return dict(n=n, avg=mean(d), median=median(d), sd=float(np.std(d,ddof=1)),
                low=min(d), high=max(d), positive=sum(v>0 for v in d), tie=sum(v==0 for v in d),
                negative=sum(v<0 for v in d), loo_min=min(leave), loo_max=max(leave))
