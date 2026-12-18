"""Rebuild the MountainCar 7B/32B ablations from a pinned, verified snapshot.

Read numeric array payloads directly with pickletools. Never unpickle the
external d3rlpy objects. Verify every transition by replay in Gymnasium.
"""
import hashlib
import json
import pickletools
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd

from audit_step5_cache import REV, ROOT, cache
from compare_step4_gpu import SEED, check, sha
from dataset_utils import TransitionCorpus, transition_corpus_sha256
from experiment_state import atomic_csv, atomic_json
from train import OFFICIAL_DATA

BASE = ROOT / "results/step6_gpu251"
OUT = BASE / "author_audit"
FILES = {"7b": Path(OFFICIAL_DATA).name,
         "32b": "MountainCar_Qwen2.5-32B-Instruct_Neps_30_20250413081613.pkl",
         **{n: f"cache_MountainCar_Neps_{n}.pkl" for n in (10,20,30)}}
BLOBS = {"7b": "a47134b8d255a7506d36699f8da8c0bac665d96d",
         "32b": "514cce2ca6f3386ede5e6c5b4d4b6497bfd40e9b",
         10: "951b0da78bf422c3fac1b79650fc8f501ff7cb49",
         20: "7654af7c213e44f106d68208e5c3ab739ab19cfc",
         30: "efe7f739eb72d8a1369b5b2ae83d5da188005b63"}


def verified(key):
    name = FILES[key]
    path = ROOT / "data" / name if key in ("7b",10) else ROOT / ".runs/step6" / (name+".source")
    b = path.read_bytes()
    git_hash = hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()
    check(git_hash == BLOBS[key], f"source differs {name}")
    return b, dict(url=f"https://github.com/duongnhatthang/LORO-legacy/blob/{REV}/data/{name}",
                   sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), git_blob=git_hash)


def replay(size):
    data, record = verified(size)
    arrays = [arg for op,arg,_ in pickletools.genops(data) if op.name == "BINBYTES"]
    # 30 episodes ordered (observations float32[*,2], actions int64, rewards float64)
    # followed by the three unused writer buffers. Only the episodes enter training.
    check(len(arrays) == 93, "unexpected array layout")
    env = gym.make("MountainCar-v0")
    obs, next_obs, actions, rewards, terminal, info = [], [], [], [], [], []
    try:
        env.reset(seed=SEED)
        for k in range(30):
            stored = np.frombuffer(arrays[3*k], "<f4").reshape(-1,2)
            a = np.frombuffer(arrays[3*k+1], "<i8")
            r = np.frombuffer(arrays[3*k+2], "<f8")
            n = len(r)
            check(0 < n <= 200 and n == len(a) == len(stored), "shape")
            check(np.isin(a,[0,1,2]).all() and (r == -1.).all(), "action/reward")
            x, _ = env.reset()
            for i in range(n):
                obs.append(x)
                x, reward, reached, truncated, _ = env.step(int(a[i]))
                check(reward == r[i], "reward replay")
                check(i == n-1 or not (reached or truncated), "record after stop")
                next_obs.append(x)
            np.testing.assert_array_equal(next_obs[-n:], stored)
            actions.extend(a)
            rewards.extend(r)
            terminal.extend([0]*(n-1)+[1])
            info.append(dict(size=size, episode=k+1, length=n, reward=r.sum(),
                             reached=reached, truncated=truncated,
                             stopped_early=not (reached or truncated), peak=stored[:,0].max(),
                             final_position=stored[-1,0], final_velocity=stored[-1,1],
                             left=(a==0).sum(), coast=(a==1).sum(), right=(a==2).sum()))
    finally:
        env.close()
    corpus = TransitionCorpus(np.asarray(obs), np.asarray(next_obs), np.asarray(actions),
                              np.asarray(rewards), np.asarray(terminal))
    return corpus, pd.DataFrame(info), dict(**record, corpus_sha256=transition_corpus_sha256(corpus))


def subset(corpus, n):
    count = sum(corpus.episode_lengths[:n])
    check(n in (10,20,30), "episodes")
    return TransitionCorpus(**{key:z[:count] for key,z in vars(corpus).items()})


def load_corpus(size, n):
    p = OUT / f"verified_{size}.npz"
    ref = json.loads((OUT / "sources.json").read_text(encoding="utf-8"))[FILES[size]]
    check(sha(p) == ref["npz_sha256"] and ref["git_blob"] == BLOBS[size], "archived data")
    with np.load(p, allow_pickle=False) as data:
        corpus = TransitionCorpus(**data)
    check(transition_corpus_sha256(corpus) == ref["corpus_sha256"], "archived trajectories")
    return subset(corpus, n)


def score(table, size, n, step, prefix, episodes):
    rows, points = [], []
    check(len(set(prefix)) == 1 and len(prefix) == n, "notebook constant prefix")
    for i in range(5):
        key = f"pretrain_{size}_{step}_{i}"
        online = np.asarray(table[key], dtype=float)
        check(len(online) >= 300-n and np.isfinite(online).all() and
              ((online >= -200) & (online <= -1)).all(), "cache")
        shown = np.r_[prefix,online[:300-n]]
        tag = dict(size=size, episodes=n, steps=step, segment=i+1)
        rows.append(dict(**tag, raw_length=len(online), history=i*len(online),
                         transitions=int(episodes.length.iloc[:n].sum()), prefix=sum(prefix),
                         first_online=online[0], shown_online=online[:300-n].sum(),
                         common_270=online[:270].sum(), score=shown.sum(),
                         first_better=int(np.argmax(online>-200))+1 if np.any(online>-200) else None))
        points.append(pd.DataFrame(dict(point=np.arange(1,301), reward=shown,
                                        phase=["prefix"]*n+["online"]*(300-n), **tag)))
    return rows, points


def main(out=OUT):
    out.mkdir(exist_ok=True, parents=True)
    sources, raw, curves, trajectories = {}, {}, [], []
    for n in [10,20,30]:
        data, sources[FILES[n]] = verified(n)
        raw[n] = cache(data)
    runs, labels = [], []
    for size in ("7b","32b"):
        corpus, episodes, source = replay(size)
        dst = out / f"verified_{size}.npz"
        np.savez_compressed(dst, **vars(corpus))
        sources[FILES[size]] = dict(**source, npz_sha256=sha(dst))
        trajectories.append(episodes)
        for n in [10,20,30]:
            for step in (1000,3000):
                part, points = score(raw[n],size,n,step,episodes.reward.iloc[:n].tolist(),episodes)
                runs.extend(part)
                curves.extend(points)
                y = np.array([d.reward.to_numpy() for d in points])
                labels.append(dict(size=size, episodes=n, steps=step, mean=y.sum(1).mean(),
                                   notebook_int=int(sum(y.mean(0))), first=part[0]["score"],
                                   later_mean=y[1:].sum(1).mean(), prefix=part[0]["prefix"],
                                   first270=part[0]["common_270"],
                                   common270_mean=np.mean([r["common_270"] for r in part])))
    table = pd.DataFrame(labels)
    check(len(runs)==60 and len(curves)==60 and table.iloc[1]["mean"] == -45453.2, "reference")
    episodes = pd.concat(trajectories, ignore_index=True)
    print(episodes.groupby("size")[["length","reward","reached","truncated","stopped_early","left","coast","right"]].sum().to_string())
    print(table.to_string(index=False))
    atomic_csv(out / "episodes.csv", episodes)
    atomic_csv(out / "windows.csv", pd.DataFrame(runs))
    atomic_csv(out / "summary.csv", table)
    atomic_csv(out / "points.csv", pd.concat(curves, ignore_index=True))
    atomic_json(out / "sources.json", sources)


if __name__ == "__main__":
    main()
