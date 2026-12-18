"""Compare matched FIFO interventions with the fixed Step 5 hidden-state probe."""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_step5_features import check_actions, model_steps
from analyze_step5_mix_sources import ARMS, EXTRA, action_dest, dest
from dataset_utils import transition_corpus_sha256
from experiment_state import atomic_csv, atomic_json
from probe_step5_transfer import DEST as TRANSFER, TIMES, Y
from run_step5_actions import replay_actions
from run_step5_boundary import ROOT, SEEDS, check, enforce_environment, initial_state, read, sha
from run_step5_controls import folder, fresh
from step5_metrics import SUMMARY, paired_stats, same_model
from step5_probes import OUT, Probes, coverage, make_bank
from train import ExperimentConfig

META = SUMMARY/"mix_actions"
DEST = OUT/"mix"
BASES = ("online200","mix200")
FIELDS = (Y,"r2_energy","r2_coast_dx30","r2_velocity","align_balanced","action_concentration","maxq_mean")


def run_dir(arm,seed):
    if arm in BASES:
        return folder(arm,seed)
    return (action_dest if arm in EXTRA else dest)(arm.removeprefix("mix_"),seed)


def action_coverage(bank, ref):
    """One row per corpus, even though the same corpus is used for five training seeds."""
    results=[]
    for source,arm in (("llm","mix200"), ("permuted","mix_permuted"), ("right","mix_right")):
        _,data,h=replay_actions(source)
        key=transition_corpus_sha256(data)
        runs=ref.loc[arm]
        check(set(runs.index)==set(SEEDS) and runs.replay.eq(h).all() and runs.data.eq(key).all(),
              "replayed data mismatch")
        results.append(dict(arm=arm,corpus_sha256=key,**coverage(data,bank)))
    frame=pd.DataFrame(results)
    anchor=pd.read_csv(OUT/"core/coverage.csv")
    prior=anchor[anchor.arm=="llm"].drop(columns=["arm","seed"]).drop_duplicates()
    pd.testing.assert_frame_equal(frame.iloc[:1].drop(columns="arm"),prior.reset_index(drop=True))
    return frame


def comparison(table):
    groups = ["arm","block"]
    check(len(table)==6*len(TIMES)*len(SEEDS) and
          table.groupby(groups).seed.nunique().eq(len(SEEDS)).all(),"unbalanced snapshots")
    check(np.isfinite(table[list(FIELDS)].to_numpy()).all(),"nonfinite probe")
    by_seed = table.pivot(index=["seed","block"],columns="arm",values=Y)
    check(by_seed.notna().all().all(),"missing timepoints")
    np.testing.assert_allclose(by_seed.xs(0,level="block").std(axis=1),0,rtol=0,atol=1e-8)
    contrasts = []
    for arm in (*ARMS,*EXTRA):
        if arm=="mix200":
            continue
        d=(by_seed.mix200-by_seed[arm]).rename("delta").reset_index()
        contrasts.append(d.assign(candidate="mix200",control=arm))
    pairs=pd.concat(contrasts,ignore_index=True)
    stats=paired_stats(pairs,["candidate","control","block"])
    summary=table.groupby(groups,sort=False).agg(n=("seed","size"),mean=(Y,"mean"),sd=(Y,"std"),
            energy=("r2_energy","mean"),velocity=("r2_velocity","mean"),coast=("r2_coast_dx30","mean"),
            alignment=("align_balanced","mean"),concentration=("action_concentration","mean")).reset_index()
    return summary,pairs,stats


def main():
    archive = read(TRANSFER/"audit.json")
    check(archive["probe"]==sha(ROOT/"step5_probes.py") and archive["bank_sha256"]==sha(OUT/"bank.csv")
          and archive["by_seed"]==sha(TRANSFER/"by_seed.csv"),"reference probe mismatch")
    check(sha(META/"sources.csv")==read(META/"audit.json")["source_sha256"],"FIFO comparison mismatch")
    ref=pd.read_csv(META/"sources.csv").set_index(["arm","seed"])
    saved=pd.read_csv(TRANSFER/"by_seed.csv").set_index(["arm","seed","block"])
    bank=make_bank()
    check((OUT/"bank.csv").read_text(encoding="utf-8").splitlines()==bank.to_csv(index=False).splitlines(),
          "probe states")
    covered=action_coverage(bank,ref)
    config=ExperimentConfig(device="cuda")
    enforce_environment(config)
    probes=Probes(bank)
    agent,envs=fresh(config)
    for env in envs:
        env.close()
    records=[]
    for seed in SEEDS:
        for arm in (*ARMS,*EXTRA):
            root=run_dir(arm,seed)
            source=ref.loc[(arm,seed)]
            check(sha(root/"provenance.json")==source.provenance_sha256,"run identity")
            same_model(root/"models/b0.d3",folder("mix200",seed)/"models/b0.d3")
            for t in TIMES:
                path=root/f"models/b{t}.d3"
                h=sha(path)
                if t in (0,290,1000):
                    check(h==(source.start_sha256 if t==0 else source[f"b{t}_sha256"]),"model identity")
                step=0 if t==0 else 200*t-(258 if arm=="online200" else 0)
                reuse = arm in BASES or t==0
                if reuse:
                    prior=saved.loc[(arm if arm in BASES else "mix200",seed,t)]
                    check(prior.grad_step==step and (h==prior.model_sha256 or t==0),"reused snapshot")
                    fields=prior[list(FIELDS)].to_dict()
                else:
                    state=initial_state(path)
                    check(model_steps(state)==step,"update budget")
                    agent.impl.modules.q_funcs.load_state_dict(state["q_funcs"])
                    _,hidden,q=probes.extract(agent)
                    check_actions(agent,probes,q)
                    measures={**probes.ridge(hidden),**probes.q_metrics(q)}
                    fields={f:measures[f] for f in FIELDS}
                records.append(dict(arm=arm,seed=seed,block=t,grad_step=step,model_sha256=h,
                                   reused_probe=reuse,**fields))
        print("Probe complete",seed,flush=True)
    table=pd.DataFrame(records)
    summary,pairs,contrasts=comparison(table)
    DEST.mkdir(exist_ok=True,parents=True)
    for label,data in dict(by_seed=table,summary=summary,paired=pairs,paired_summary=contrasts,
                           action_coverage=covered).items():
        atomic_csv(DEST/f"{label}.csv",data)
    atomic_json(DEST/"audit.json",dict(snapshots=len(table),seeds=list(SEEDS),blocks=list(TIMES),
        reused=int(table.reused_probe.sum()),layer=2,bank_sha256=sha(OUT/"bank.csv"),
        probe=sha(ROOT/"step5_probes.py"),script=sha(Path(__file__)),by_seed=sha(DEST/"by_seed.csv"),
        sources=sha(META/"sources.csv"),coverage=sha(DEST/"action_coverage.csv")))
    print(summary.pivot(index="block",columns="arm",values="mean").round(4).to_string())


if __name__=="__main__":
    main()
