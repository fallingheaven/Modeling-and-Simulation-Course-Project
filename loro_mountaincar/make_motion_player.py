"""Build a self-contained, offline comparison of the recorded 64-start MountainCar trials.

Use float64 starting positions, action runs, terminal flags and native states at rounding boundaries.
Node verifies all visible states after playback against the float32 Gym observations.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

import numpy as np

from mechanism_metrics import INITIAL, SEEDS

ROOT=Path(__file__).resolve().parent
BASE=ROOT/"results/improvements/mechanism"
TARGET=ROOT.parent/"docs/MountainCar轨迹回放.html"
TEMPLATE=ROOT/"templates/mountaincar_tracks.html"
CHECKER=ROOT/"check_motion_player.cjs"
KEYS={"RBC":"32B 行为克隆","M7BC":"7B 行为克隆","RD":"32B 动作监督","M7D":"7B 动作监督",
      "R":"32B 原版 DDQN","M7":"7B 原版 DDQN"}
KINDS={"keep":"继承","reset":"清空 Adam","head":"换头组合"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(actions):
    """Store readable (action, duration) runs, one pair per uninterrupted push or coast."""
    return tuple((int(k), sum(1 for _ in g)) for k,g in itertools.groupby(actions))


def bundle(preview=False):
    if preview:
        paths=sorted((BASE/"tracks").glob("*/*/b*.json"))
        names=[p.with_suffix(".npz").relative_to(BASE).as_posix() for p in paths]
        journal={}
    else:
        audit=json.loads((BASE/"audit.json").read_text(encoding="utf8"))
        journal=audit["tracks"]
        names=list(journal)
        if len(names)!=911 or not audit["complete"]:
            raise RuntimeError("incomplete reference")
    ids={}
    runs={}
    steps=0
    samples=hashlib.sha256()
    for name in names:
        path=BASE/name
        meta=path.with_suffix(".json")
        stamp=json.loads(meta.read_text(encoding="utf8"))
        if digest(path)!=stamp["table"] or (journal and journal[name]["tag"]!=digest(meta)):
            raise RuntimeError("changed replay "+str(path))
        kind,arm,s,b=[stamp[k] for k in ("kind","arm","seed","block")]
        runs.setdefault(kind+"/"+arm,{}).setdefault(s,{})
        with np.load(path,allow_pickle=False) as f:
            pos,act,length,win=(f[k] for k in ("states","actions","steps","success"))
            np.testing.assert_array_equal(f["starts"],SEEDS)
        items=[]
        for i,t in enumerate(length):
            key=encode(act[i,:t].tolist())
            rid=ids.setdefault(key,len(ids))
            items.append(2*rid+int(win[i]))
            steps+=int(t)
            samples.update(pos[i,:t+1].astype("<f4").tobytes())
        runs[kind+"/"+arm][s][b]=items
    # Each reset model has exactly the same Q function as its parent at block 0.
    # JS resolves this alias without duplicating that data in the report.
    return dict(arms=KEYS,kinds=KINDS,starts=INITIAL.tolist(),reset0=int(SEEDS[0]),
                actions=list(ids),trials=runs,n_models=len(names),n_steps=steps,
                observations_sha256=samples.hexdigest(),order=names,
                preview=preview)



def exact_episodes(data):
    """Preserve authoritative observations on cross-language rounding boundaries.

    Compare the raw V8 integration with the stored arrays before emitting HTML.
    Only a one-ULP rounding difference may opt an episode into native storage.
    Other discrepancies, including terminal/length changes, stop the build.
    """
    data["recorded"]={}
    probe=subprocess.run(["node",str(CHECKER),"--raw"],check=True,cwd=ROOT,
                         input=json.dumps(data,ensure_ascii=False).encode("utf8"),stdout=subprocess.PIPE)
    states=np.frombuffer(probe.stdout,dtype="<f4").reshape(-1,2)
    offset=0
    for name in data["order"]:
        p=BASE/name
        tag=json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        items=data["trials"][tag["kind"]+"/"+tag["arm"]][tag["seed"]][tag["block"]]
        with np.load(p,allow_pickle=False) as f:
            pos,T=f["states"],f["steps"]
        mask=np.arange(201)[None,:]<=T[:,None]
        expected=pos[mask]
        actual=states[offset:offset+len(expected)]
        offset+=len(expected)
        if np.array_equal(actual,expected):
            continue
        np.testing.assert_array_max_ulp(actual,expected,maxulp=1)
        idx=np.unique(np.nonzero(mask)[0][(actual!=expected).any(axis=1)])
        for i in idx:
            record=pos[i,:T[i]+1].astype("<f4").reshape(-1).tolist()
            data["recorded"][f"{items[i]}:{i}"]=record
            print("Native observations",name,int(SEEDS[i]))
    if offset!=len(states):
        raise ValueError("wrong replay length")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    cli.add_argument("--preview",action="store_true",help="develop layout in .runs only")
    args=cli.parse_args()
    data=bundle(args.preview)
    exact_episodes(data)
    page=TEMPLATE.read_text(encoding="utf-8")
    marker="__MOUNTAINCAR_JSON__"
    if page.count(marker)!=1:
        raise ValueError("template data marker")
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    html=page.replace(marker,payload).encode("utf-8")
    path=ROOT/".runs/improvements/preview-motion.html" if args.preview else TARGET
    target=path if args.verify else path.with_suffix(".test.html")
    if args.verify:
        if path.read_bytes()!=html:
            raise ValueError("page out of date")
    else:
        target.write_bytes(html)
    subprocess.run(["node",str(CHECKER),str(target)],check=True,cwd=ROOT)
    if not args.verify:
        target.replace(path)
    print(path,len(html),digest(path))


if __name__=="__main__":
    main()
