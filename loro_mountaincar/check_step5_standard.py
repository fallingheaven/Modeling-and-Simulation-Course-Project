"""Secondary probe check, reusing the ten existing standard-timing networks."""
import numpy as np
import pandas as pd

from compare_step4_gpu import CONTROL, RESULTS
from experiment_state import atomic_csv
from run_step5_boundary import ROOT, SEED, SEEDS, check, initial_state, read, sha, source
from run_step5_controls import fresh
from step5_metrics import fixed_eval
from step5_probes import OUT, Probes, make_bank
from train import ExperimentConfig

DEST = OUT/"timing"


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    probe = Probes(make_bank())
    rows,fixed = [],[]
    for seed in SEEDS:
        model,envs = fresh(ExperimentConfig(seed=seed,device="cuda"))
        for env in envs:
            env.close()
        for arm in ("llm","random"):
            _,parent,_ = source(arm,seed)
            base = CONTROL if seed==SEED else RESULTS/"gpu_transition_ablation_controlled_5seed"
            path = base/f"{arm}_standard__seed{seed}"
            meta = read(path/"metadata.json")
            a = meta["fingerprint"]
            b = parent["fingerprint"]
            check(a["transition_format"] == "standard" and meta["config"]["seed"] == seed and
                  meta["config"]["pretrain_steps"] == 3000 and a["pretrain_seed_reset_after_data_construction"],
                  "standard identity")
            for key in ["transition_corpus_sha256","versions","torch_threads","resolved_device"]:
                check(a[key]==b[key],key)
            p = path/"models/initial.d3"
            q = initial_state(p)
            check(all(t["step"].item()==3000 for t in q["optim"]["state"].values()), "Adam count")
            model.impl.modules.q_funcs.load_state_dict(q["q_funcs"])
            _,h,values = probe.extract(model)
            f = fixed_eval(p,arm,seed)
            rows.append(dict(arm=arm,seed=seed,transition="standard",model_sha256=sha(p),
                        corpus_sha256=a["transition_corpus_sha256"],fixed64=f.success.sum(),
                        **probe.ridge(h),**probe.q_metrics(values)))
            fixed.append(f)
    main_layer = pd.read_csv(OUT/"core/probe_by_seed.csv")
    main_layer = main_layer[(main_layer.layer==2)&(main_layer.phase=="offline")&
                            (main_layer.pretrain_step==3000)&main_layer.arm.isin(["llm","random"])]
    check(len(main_layer)==10,"matching models")
    standard = pd.DataFrame(rows)
    metrics = [k for k in standard if k.startswith("r2_") or k=="direction_balanced"]
    compare = pd.concat([main_layer[["arm","seed",*metrics]].assign(transition="author_shift"),
                         standard[["arm","seed","transition",*metrics]]],ignore_index=True)
    check(compare.groupby(["arm","transition"]).seed.nunique().eq(5).all(), "seed count")
    averages = compare.groupby(["arm","transition"])[metrics].mean().reset_index()
    print(averages.round(6).to_string(index=False))
    print("Fixed starts",standard.groupby("arm").fixed64.sum().to_dict())
    atomic_csv(DEST/"comparison.csv",compare)
    atomic_csv(DEST/"means.csv",averages)
    atomic_csv(DEST/"standard.csv",standard)
    atomic_csv(DEST/"fixed_starts.csv",pd.concat(fixed,ignore_index=True))


if __name__=="__main__":
    main()
