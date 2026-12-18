"""Validated numeric data and paths for the isolated 7B / 14B comparison."""
from pathlib import Path

import numpy as np

from prompt_pair import (BASE as A_BASE, CACHE as A_CACHE, DATA as A_DATA, ROOT, SEEDS, WIDTH,
                         corpus, digest, ensure, load_group, read, validate)

BASE = ROOT / "results/teacher14"
DATA = BASE / "collection"
PANEL = BASE / "state_probe"
CACHE = ROOT / ".runs/teacher14"
WEIGHTS = ROOT / ".runs/qwen14/verified"
REFERENCE = A_BASE / "state_probe"
A_PROTOCOL = "332e2e6db22ee0c12cd58c497bda99006c09f3f18b1a3e0971d2eb52330effe2"
SELECTION = "3a48d6304f625f431435ac381cf703ac3f4f63c5b56051e04a9892d922b4b14d"
LABELS = ("A","C")
LONG = (500,1000)
BLOCKS = (0,1,10,50,100,200,290)


def source(arm):
    ensure(arm in LABELS, "unknown teacher")
    return A_DATA if arm == "A" else DATA


def series(arm, group):
    folder = source(arm)
    meta = read(folder/f"{arm}{group}.json")
    ensure(digest(A_DATA/"protocol.json") == A_PROTOCOL, "A generation protocol")
    for suffix,key in ((".npz","data"),("_steps.csv","steps"),("_calls.csv","calls")):
        ensure(digest(folder/f"{arm}{group}{suffix}") == meta[f"{key}_sha256"], "mismatched data")
    ensure(meta["arm"] == arm and meta["group"] == group and
           meta["protocol"] == digest(folder/"protocol.json"), "wrong group or protocol")
    if arm == "A":
        return load_group("A",group)
    ensure(read(DATA/"protocol.json")["baseline"] == A_PROTOCOL, "wrong baseline")
    with np.load(folder/f"C{group}.npz",allow_pickle=False) as f:
        data = {k:f[k] for k in f.files}
    ids = range(group*WIDTH+1,(group+1)*WIDTH+1)
    ensure(validate(data,ids)==meta["lengths"],"failed replay")
    return data


def combined(arm, groups):
    blocks=[series(arm,i) for i in groups]
    return {k:np.concatenate([d[k] for d in blocks]) for k in blocks[0]}


def trim_to_lengths(data, lengths):
    """Take real prefixes at each matched reset. Only the learning boundary is synthetic."""
    from dataset_utils import TransitionCorpus
    ensure(len(lengths)==WIDTH and np.array_equal(np.unique(data["episodes"]),np.arange(1,WIDTH+1)),
           "expected the first ten demonstrations")
    parts=[]
    for e,limit in enumerate(lengths,1):
        choice=np.flatnonzero(data["episodes"]==e)
        ensure(0<limit<=len(choice),"invalid per-episode prefix")
        parts.append(choice[:limit])
    subset=np.concatenate(parts)
    end=np.zeros(len(subset),dtype=np.float32)
    end[np.cumsum(lengths)-1]=1
    return TransitionCorpus(data["observations"][subset],data["next_observations"][subset],
                            data["actions"][subset],data["rewards"][subset],end)


def inputs(arm):
    if arm=="Aeq":
        return trim_to_lengths(series("A",0),read(DATA/"C0.json")["lengths"])
    return corpus(series(arm,0))


def folder(arm, seed):
    ensure(arm in ("A","C","Aeq") and seed in SEEDS,"invalid run identity")
    return BASE/"train"/f"{arm}_{seed}"


def trained(arm, seed, section):
    if arm=="A" and section in ("offline","b290"):
        return A_BASE/"train"/f"A_{seed}"/section
    return folder(arm,seed)/section


def weights(arm,seed,block):
    return trained(arm,seed,"b290" if block<=290 else "b1000")/f"models/b{block}.d3"
