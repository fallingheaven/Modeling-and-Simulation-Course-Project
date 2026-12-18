"""Compare frozen readouts at equal early budgets and at the two round endpoints."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_step5_features import check_actions, model_steps
from analyze_step6 import OUT as SCREEN
from analyze_step7 import CONTRASTS, OUT
from experiment_state import atomic_csv, atomic_json
from prepare_step7 import GRID, load_record
from run_step5_boundary import ROOT, SEEDS, check, enforce_environment, initial_state, read, sha
from run_step5_controls import fresh
from run_step6_matrix import REUSED,tag
from run_step7_confirmation import path_for
from step5_metrics import fixed_eval, paired_stats
from step5_probes import OUT as FEAT, Probes, make_bank
from train import ExperimentConfig

FIELDS = ["r2_position","r2_velocity","r2_energy","r2_coast_dx30","r2_swing_steps",
          "direction_balanced","align_balanced","action_concentration","maxq_mean"]
KEY = ["arm","seed","phase","pretrain_step","segment","block"]


def saved_readouts():
    frames = []
    for label in ("core","early"):
        folder = FEAT / label
        info = read(folder/"audit.json")
        check(info["scripts"]["step5_probes.py"]==sha(ROOT/"step5_probes.py") and
              info["archive_sha256"]==sha(folder/"models.csv") and
              info["bank_sha256"]==sha(FEAT/"bank.csv"),"probe archive")
        models = pd.read_csv(folder/"models.csv")
        hidden = pd.read_csv(folder/"probe_by_seed.csv").query("layer==2")
        policy = pd.read_csv(folder/"policy_by_seed.csv")
        merged = models.merge(hidden,on=KEY,validate="1:1").merge(policy,on=KEY,validate="1:1")
        frames.append(merged[["model_sha256",*FIELDS]].dropna(subset=["model_sha256"]))
    screen = pd.read_csv(SCREEN/"offline.csv")
    frames.append(screen[["model_sha256",*FIELDS]])
    df = pd.concat(frames,ignore_index=True)
    for _,grp in df[df.duplicated("model_sha256",keep=False)].groupby("model_sha256"):
        data = grp[FIELDS].to_numpy()
        np.testing.assert_allclose(data, np.tile(data[0],(len(data),1)),atol=1e-7,rtol=1e-6)
    return df.drop_duplicates("model_sha256").set_index("model_sha256")


def schedule(item,seed,offline):
    if offline:
        yield "offline",0,0,load_record(item,seed)[0]
    else:
        for k,t in [(1,t) for t in (10,50,100,200,300-item[1])]+[(5,300-item[1])]:
            name = f"b{t}" if t<=200 else f"r{k}_end"
            yield name,k,t,path_for(item,seed,k)/f"models/b{t}.d3"


def old_offline(item,seed,p,old):
    if item!=REUSED:
        return fixed_eval(p,tag(*item),seed)
    f = old[(old.phase=="offline")&(old.arm=="llm")&(old.training_seed==seed)]
    f = f[["eval_seed","start","peak","reward","success","left","coast","right","training_seed"]]
    return f.rename(columns={"eval_seed":"seed"}).assign(run=tag(*item),model_sha256=sha(p))


def main(offline):
    cfg = ExperimentConfig(device="cuda")
    enforce_environment(cfg)
    bank = make_bank()
    check((FEAT/"bank.csv").read_text(encoding="utf-8").splitlines()==bank.to_csv(index=False).splitlines(),
          "different probe bank")
    probe = Probes(bank)
    model,envs = fresh(cfg)
    for env in envs:
        env.close()
    saved = saved_readouts()
    if offline:
        old = pd.read_csv(FEAT/"core/fixed_starts.csv")
    else:
        check(sha(OUT/"windows.csv")==read(OUT/"audit.json")["windows_sha256"],"checked windows")
        windows = pd.read_csv(OUT/"windows.csv").set_index(["arm","seed","segment"])
    records,starts = [],[]
    for seed in SEEDS:
        for item in GRID:
            arm = tag(*item)
            for name,k,t,path in schedule(item,seed,offline):
                digest = sha(path)
                if offline:
                    f = old_offline(item,seed,path,old)
                    check(len(f)==64 and f.model_sha256.eq(digest).all(),"offline starts")
                    starts.append(f)
                else:
                    ref = windows.loc[(arm,seed,k)]
                    check(ref.provenance_sha256==sha(path.parent.parent/"provenance.json"),"window source")
                    if t==300-item[1]:
                        check(ref.model_sha256==digest,"window end hash")
                state = initial_state(path)
                step = model_steps(state)
                check(step==item[2] if offline else step>item[2],"update count")
                reuse = digest in saved.index
                if reuse:
                    scores = saved.loc[digest].to_dict()
                else:
                    model.impl.modules.q_funcs.load_state_dict(state["q_funcs"])
                    _,h,q = probe.extract(model)
                    check_actions(model,probe,q)
                    values = {**probe.ridge(h),**probe.q_metrics(q)}
                    scores = {key:values[key] for key in FIELDS}
                records.append(dict(arm=arm,seed=seed,checkpoint=name,segment=k,block=t,
                    total_online=(k-1)*(300-item[1])+t if k else 0,grad_step=step,
                    model_sha256=digest,reused_probe=reuse,**scores))
        print("Readouts",seed,flush=True)
    table = pd.DataFrame(records)
    name = "offline_readout" if offline else "readout"
    OUT.mkdir(parents=True,exist_ok=True)
    if offline:
        fixed = pd.concat(starts,ignore_index=True)
        atomic_csv(OUT/"offline_starts.csv",fixed)
        success = fixed.groupby("model_sha256").success.sum()
        table["success64"] = table.model_sha256.map(success)
        check(len(success)==30 and table.success64.notna().all(),"offline model count")
    else:
        check(sha(OUT/"offline_readout.csv")==read(OUT/"offline_readout.json")["rows_sha256"],
              "offline readout changed")
        off = pd.read_csv(OUT/"offline_readout.csv").drop(columns=["success64"])
        table = pd.concat([off,table],ignore_index=True)
    check(len(table)==(30 if offline else 210) and np.isfinite(table[FIELDS].to_numpy()).all(),
          "incomplete readouts")
    check(table.groupby(["arm","checkpoint"]).seed.nunique().eq(5).all(),"probe seed count")
    means = table.groupby(["arm","checkpoint"],sort=False)[FIELDS].mean().reset_index()
    atomic_csv(OUT/f"{name}.csv",table)
    atomic_csv(OUT/f"{name}_means.csv",means)
    records = []
    for a,b in CONTRASTS:
        idx = ["seed","checkpoint"]
        left,right = [table[table.arm==arm].set_index(idx).r2_swing_steps for arm in (a,b)]
        records.append((left-right).rename("delta").reset_index().assign(candidate=a,control=b))
    paired = pd.concat(records,ignore_index=True)
    check(paired.delta.notna().all(),"pair")
    atomic_csv(OUT/f"{name}_pairs.csv",paired)
    atomic_csv(OUT/f"{name}_summary.csv",paired_stats(paired,["candidate","control","checkpoint"]))
    atomic_json(OUT/f"{name}.json",dict(rows=len(table),reused=int(table.reused_probe.sum()),
        rows_sha256=sha(OUT/f"{name}.csv"),bank_sha256=sha(FEAT/"bank.csv"),
        probe=sha(ROOT/"step5_probes.py"),runner=sha(Path(__file__))))
    print(means.pivot(index="checkpoint",columns="arm",values="r2_swing_steps").round(4).to_string())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["offline","online"])
    main(p.parse_args().stage=="offline")
