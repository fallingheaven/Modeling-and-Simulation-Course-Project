"""Small paired summaries for reading the prompt experiment. No training."""
import pandas as pd

from prompt_pair import BASE, ROOT, SEEDS, STEPS, digest, ensure, read, rows, save, table

OUT = BASE/"summary"
SRC = BASE/"analysis/b290"
OLD = ROOT/"results/step7_gpu251"
METRICS = ("r2_velocity","r2_energy","r2_coast_dx30","r2_swing_steps")
BLOCKS = tuple(b for b in STEPS if b!=1)


def describe(frame, keys, statistics):
    records = []
    for tag, part in frame.groupby(keys,sort=False):
        if not isinstance(tag,tuple):
            tag = (tag,)
        info = dict(zip(keys,tag))
        for key in statistics:
            both = part.pivot(index="seed",columns="arm",values=key)
            ensure(tuple(both.index) == SEEDS and not both.isna().any().any(),"missing paired seed")
            delta = both.B-both.A
            records.append(dict(**info,metric=key,A=both.A.mean(),B=both.B.mean(),
                diff=delta.mean(),sd_diff=delta.std(ddof=1),higher=int((delta>0).sum()),
                tied=int((delta==0).sum()),lower=int((delta<0).sum()),
                **{f"diff_{s}":float(delta[s]) for s in SEEDS}))
    return records


def archived():
    index=read(OLD/"inventory.json")
    ensure(index["analysis_files_sha256"]==digest(OLD/"analysis_files.csv"),"old inventory")
    hashes={r["path"]:r["sha256"] for r in rows(OLD/"analysis_files.csv")}
    cols=["arm","seed","block",*METRICS]
    def original(rel):
        path=ROOT/rel
        ensure(digest(path)==hashes[rel],rel)
        return path
    original("step5_probes.py")
    def layer(name):
        frame=pd.read_csv(original(f"results/step5_gpu251/features/{name}/probe_by_seed.csv"))
        return frame[frame.layer==2]
    core,early = layer("core"),layer("early")
    pre=core[(core.phase=="offline") & (core.pretrain_step==3000)]
    short=early[(early.phase=="short") & (early.segment==1)]
    data=pd.concat([pre,short],ignore_index=True)
    extra=data[data.arm.isin(["random","llm"]) & data.block.isin(BLOCKS)]
    return pd.concat([core[core.phase=="untrained"][cols],extra[cols]],ignore_index=True)


def summarize():
    verified=read(SRC/"verification.json")
    for name,sha in verified["files"].items():
        ensure(sha==digest(SRC/name),name)
    features=pd.read_csv(SRC/"features.csv")
    features=features[features.block.isin(BLOCKS)]
    controls=archived()
    avg=pd.concat([features,controls],ignore_index=True).groupby(["arm","block"])[list(METRICS)]
    ensure(avg.size().eq(5).all() and len(avg)==25,"readout references")
    table(OUT/"features.csv",avg.mean().reset_index().to_dict("records"))
    table(OUT/"feature_pairs.csv",describe(features,["block"],METRICS))
    fixed=pd.read_csv(SRC/"fixed_by_model.csv")
    table(OUT/"fixed_pairs.csv",describe(fixed,["block"],("goals","mean_return","mean_peak")))
    if verified["episodes_held_out"]==20:
        actions=pd.read_csv(SRC/"actions.csv")
        own=actions[actions.arm==actions.reference]
        metrics=["agreement","left_recall","right_recall","balanced_lr"]
        table(OUT/"held_out.csv",own.groupby(["arm","block"])[metrics].mean().reset_index().to_dict("records"))
        transfer=BASE/"transfer"
        meta=read(transfer/"audit.json")
        for name,sha in meta["files"].items():
            ensure(sha==digest(transfer/name),name)
        d=pd.read_csv(transfer/"agreement.csv")
        groups=["reference","arm","split","input","offline","block"]
        ensure(d.groupby(groups).size().eq(5).all(),"action references")
        table(OUT/"agreement.csv",d.groupby(groups)[metrics].mean().reset_index().to_dict("records"))
        switches=pd.read_csv(transfer/"changes.csv")
        table(OUT/"switches.csv",switches.groupby(["offline","block","motion"]).mean(numeric_only=True)
              .drop(columns="seed").reset_index().to_dict("records"))
    save(OUT/"audit.json",dict(script=digest(ROOT/"summarize_prompt_checks.py"),
        source=digest(SRC/"verification.json"),held_out=verified["episodes_held_out"],
        files={f.name:digest(f) for f in sorted(OUT.glob("*.csv"))}))
    print("Paired summaries verified and saved.",flush=True)


if __name__=="__main__":
    summarize()
