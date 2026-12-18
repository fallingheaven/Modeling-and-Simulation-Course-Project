"""Audit collected traces and quantify changes in teacher behavior without fitting DDQN."""
import argparse
import math

import numpy as np
import pandas as pd

from analyze_teacher_lookup import SCALE, evaluate, lookup
from analyze_teacher_prefix import coverage, reference_states
from prompt_pair import (ARMS, BASE, DATA, HINT, PROMPTS, ROOT, WIDTH, digest, ensure, load_group,
                         read, rows, save, table)
import gymnasium as gym


OUT = BASE / "teachers"


def joined(arm, groups):
    parts = [load_group(arm, g) for g in groups]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def episode_table(arm, groups):
    items, times = [], []
    for g in groups:
        label = f"{arm}{g}"
        meta = read(DATA / f"{label}.json")
        for suffix in ("steps", "calls"):
            ensure(digest(DATA / f"{label}_{suffix}.csv") == meta[f"{suffix}_sha256"], "trace hash")
        d = load_group(arm, g)
        trace = pd.read_csv(DATA / f"{label}_steps.csv", float_precision="round_trip")
        calls = pd.read_csv(DATA / f"{label}_calls.csv")
        ensure(calls["count"].sum() == len(trace) == len(d["actions"]), "token accounting")
        np.testing.assert_array_equal(trace[["x", "v"]].to_numpy(), d["observations"])
        np.testing.assert_array_equal(trace[["x_next", "v_next"]].to_numpy(), d["next_observations"])
        for key, dest in (("episode","episodes"), ("reward","rewards"), ("action","actions"),
                          ("terminated","terminated"), ("truncated","truncated")):
            np.testing.assert_array_equal(trace[key].to_numpy(), d[dest])
        ensure(np.array_equal(calls.step.to_numpy(), np.arange(1, len(calls)+1)), "call order")
        times.append(dict(arm=arm, group=g, transitions=len(trace), calls=len(calls),
                          seconds=float(calls.seconds.sum()), in_tokens=int(trace.prompt_tokens.sum()),
                          out_tokens=int(trace.generated_tokens.sum())))
        for ep, df in trace.groupby("episode", sort=True):
            np.testing.assert_array_equal(df.step, np.arange(1, len(df)+1))
            a, v = df.action.to_numpy(), df.v.to_numpy()
            counts = np.bincount(a, minlength=3)
            items.append(dict(arm=arm, episode=int(ep), split="train" if g == 0 else "held_out",
                              x0=float(df.x.iloc[0]), steps=len(df), reached=int(df.terminated.iloc[-1]),
                              truncated=int(df.truncated.iloc[-1]), reward=int(df.reward.sum()),
                              left=int(counts[0]), coast=int(counts[1]), right=int(counts[2]),
                              switches=int((a[1:] != a[:-1]).sum()), peak=float(df.x_next.max()),
                              low=float(df.x_next.min()), peak_speed=float(df.v_next.abs().max()),
                              moving_left=int((v<0).sum()), left_when_left=int(((v<0)&(a==0)).sum()),
                              moving_right=int((v>0).sum()), right_when_right=int(((v>0)&(a==2)).sum()),
                              with_motion=int((a==np.where(v < 0, 0, 2)).sum()),
                              fallback=int(df.fallback.sum()), invalid_last_digit=int(df.invalid_last_digit.sum()),
                              no_digit=int(df.no_digit.sum()), capped=int(df.hit_cap.sum())))
    return items, times


def fraction(num, den):
    return float(num/den) if den else math.nan


def summary(frame, label):
    count = frame.sum(numeric_only=True)
    r = dict(arm=frame.arm.iloc[0], split=label, episodes=len(frame),
             reached=int(count.reached), avg_steps=frame.steps.mean(),
             avg_peak=frame.peak.mean(), avg_peak_speed=frame.peak_speed.mean(),
             avg_switches=frame.switches.mean(),
             left_if_left=fraction(count.left_when_left, count.moving_left),
             right_if_right=fraction(count.right_when_right, count.moving_right),
             motion_match=fraction(count.with_motion, count.steps))
    for col in ("steps","left","coast","right","moving_left","left_when_left",
                "moving_right","right_when_right","fallback","invalid_last_digit","no_digit","capped"):
        r[col] = int(count[col])
    return r


def compare(byarm, label):
    a, b = [frame.set_index("episode") for frame in byarm]
    np.testing.assert_array_equal(a.x0.to_numpy(), b.x0.to_numpy())
    ensure(a.index.equals(b.index), "episode alignment")
    for key in ["reward", "peak", "peak_speed", "reached", "switches"]:
        x = b[key] - a[key]
        yield dict(split=label, measure=key, n=len(x), mean_B_minus_A=x.mean(), std=x.std(ddof=1),
                   min=x.min(), max=x.max(), greater=int((x>0).sum()),
                   same=int((x==0).sum()), less=int((x<0).sum()))


def neighbor_predictions(train, states, shifted=True):
    keys = train["next_observations"] if shifted else train["observations"]
    xy = (keys / SCALE).T
    return np.concatenate([lookup(states[i:i+128], xy, train["actions"], 5)
                           for i in range(0, len(states), 128)])


def neighbor_check():
    envs = [gym.make("MountainCar-v0") for _ in range(32)]
    try:
        bank = reference_states(envs[0])
        stats, tests = [], []
        for arm in ARMS:
            train = load_group(arm, 0)
            for shifted in (False, True):
                x = train["next_observations" if shifted else "observations"]
                samples = np.column_stack([x, train["actions"]])
                timing = "author_shift" if shifted else "standard"
                trials = list(evaluate(envs, samples, 5, range(940000, 940320)))
                ensure(sorted(r["seed"] for r in trials) == list(range(940000, 940320)), "start count")
                tests.extend(dict(arm=arm, keys=timing, **r) for r in sorted(trials, key=lambda r: r["seed"]))
                r = dict(arm=arm, keys=timing, steps=len(samples), n=len(trials),
                         reached=sum(item["reached"] for item in trials),
                         mean_steps=np.mean([item["steps"] for item in trials]))
                for k, scale in (("fine",.5), ("base",1.), ("coarse",2.)):
                    r[f"state_{k}"], r[f"pair_{k}"] = coverage(bank, samples, scale)
                stats.append(r)
    finally:
        for env in envs:
            env.close()
    table(OUT / "lookup.csv", stats)
    table(OUT / "lookup_episodes.csv", tests)
    return stats


def analyze(through, test_lookup):
    proto = read(DATA / "protocol.json")
    ensure(proto["prompts"] == PROMPTS and PROMPTS["B"].replace(" "+HINT, "") == PROMPTS["A"], "prompt delta")
    groups = list(range(through))
    split_records, costs, stats, differences = [], [], [], []
    for arm in ARMS:
        episodes, timing = episode_table(arm, groups)
        split_records.extend(episodes)
        costs.extend(timing)
    frame = pd.DataFrame(split_records)
    for label in ("train", "held_out", "all"):
        df = frame if label == "all" else frame[frame.split == label]
        if df.empty:
            continue
        pair = [df[df.arm == arm] for arm in ARMS]
        stats.extend([summary(part, label) for part in pair])
        differences.extend(compare(pair, label))
    ensure(len(frame) == len(groups)*WIDTH*2, "incomplete experiment")
    table(OUT / "episodes.csv", split_records)
    table(OUT / "costs.csv", costs)
    table(OUT / "summary.csv", stats)
    table(OUT / "differences.csv", differences)
    if test_lookup:
        print(pd.DataFrame(neighbor_check())[["arm","keys","reached","mean_steps"]].to_string(index=False))
    print(pd.DataFrame(stats)[["arm","split","steps","reached","left","coast","right",
                               "left_if_left","avg_peak_speed","fallback"]].round(4).to_string(index=False))
    save(OUT / "audit.json", dict(groups=groups, protocol=digest(DATA / "protocol.json"),
         collection=[digest(DATA/f"{a}{g}.json") for a in ARMS for g in groups],
         generator=digest(ROOT/"collect_prompt_pair.py"), analysis=digest(ROOT/"analyze_prompt_data.py"),
         episodes=len(frame), actions=int(frame.steps.sum())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--through", type=int, choices=(1,2,3), default=3)
    ap.add_argument("--lookup", action="store_true")
    args = ap.parse_args()
    analyze(args.through, args.lookup)
