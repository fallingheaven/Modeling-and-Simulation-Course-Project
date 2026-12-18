"""Re-read the second hidden layer and action logits on the frozen step-5 state bank."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from experiment_state import atomic_csv
from improvement_data import ROOT,OUT,WORK,SEEDS
from prompt_pair import read,rows,save,digest,ensure
from step5_probes import make_bank,Probes
from run_step5_boundary import DEVICE,enforce_environment
from train import ExperimentConfig,load_pretrained_ddqn
from summarize_improvements import ANALYSIS

OLD=ROOT/'results/step5_gpu251/features'
INV=ROOT/'results/step7_gpu251'
DIR=OUT/'features'


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true')
    opts=p.parse_args()
    enforce_environment(ExperimentConfig(device='cuda'))
    DIR.mkdir(parents=True,exist_ok=True)
    ensure(digest(INV/'analysis_files.csv')==read(INV/'inventory.json')['analysis_files_sha256'],'feature inventory')
    hashes={r['path']:r['sha256'] for r in rows(INV/'analysis_files.csv')}
    for path in [OLD/'bank.csv',OLD/'core/probe_by_seed.csv',ROOT/'step5_probes.py']:
        ensure(hashes[path.relative_to(ROOT).as_posix()]==digest(path),'feature reference')
    bank=make_bank()
    pd.testing.assert_frame_equal(bank,pd.read_csv(OLD/'bank.csv',float_precision='round_trip'),
                                   check_dtype=False,atol=1e-12,rtol=1e-12)
    ensure(len(bank)==16384,'state bank')
    test=Probes(bank)
    code=digest(Path(__file__))
    f=ANALYSIS/'models.csv'
    ensure(digest(f)==read(ANALYSIS/'manifest.json')['files']['models'],'model index')
    tables=[pd.read_csv(f)]
    archive=OUT/'archive32/analysis'
    extra=archive/'models.csv'
    indices={'main':digest(f)}
    if extra.exists():
        ensure(digest(extra)==read(archive/'audit.json')['files']['models'],'archive index')
        tables.append(pd.read_csv(extra))
        indices['archive32']=digest(extra)
    df=pd.concat(tables,ignore_index=True)
    ensure(not df.duplicated(['arm','seed','block']).any(),'duplicate snapshots')
    if not opts.partial:
        from status_improvements import cases
        expected={(a,s) for _,a,s,*_ in cases()}
        ensure(expected==set(zip(df.arm,df.seed)),'missing trials')
        ensure(read(ANALYSIS/'manifest.json')['complete'] and read(ANALYSIS/'manifest.json')['deep']
               and read(archive/'audit.json')['deep'] and not read(archive/'audit.json')['missing'],'summary not final')
    all_rows=[]
    cache=WORK/'features'
    cache.mkdir(exist_ok=True,parents=True)
    for r in df.itertuples():
        if r.block==1:
            continue
        p=ROOT/r.path
        ensure(digest(p)==r.sha256,'snapshot')
        sub=cache/f'{r.sha256}.json'
        if sub.exists() and read(sub)['code']==code:
            scores=read(sub)['scores']
        else:
            model=load_pretrained_ddqn(p,DEVICE)
            _,h,q=test.extract(model)
            ensure(np.isfinite(q).all() and np.isfinite(h).all(),'invalid model')
            scores=dict(**test.ridge(h),**test.q_metrics(q))
            scores={k:float(v) for k,v in scores.items()}
            save(sub,dict(code=code,scores=scores))
            del model,h,q
        all_rows.append(dict(arm=r.arm,seed=r.seed,block=r.block,scheduled=r.scheduled,
            first_event=r.first_event,rolling_event=r.rolling_event,sha256=r.sha256,**scores))
    metrics=pd.DataFrame(all_rows)
    metrics.insert(0,'cohort',np.where(metrics.seed<=max(SEEDS),'initial','confirm'))
    atomic_csv(DIR/'by_seed.csv',metrics)
    cols=['r2_swing_steps','r2_energy','r2_velocity','direction_balanced','q_mean','q_gap_median',
          'choose_left','choose_right','align_balanced','align_swing']
    raw=pd.read_csv(OLD/'core/probe_by_seed.csv')
    baseline=raw[(raw.arm=='untrained') & (raw.layer==2)][['seed',*cols[:4]]]
    ensure(len(baseline)==5,'untrained')
    atomic_csv(DIR/'untrained.csv',baseline)
    summary=metrics[metrics.scheduled==1].groupby(['cohort','arm','block'],sort=False)[cols].mean().reset_index()
    atomic_csv(DIR/'mean.csv',summary)
    save(DIR/'audit.json',dict(code=code,model_index=digest(f),indices=indices,complete=not opts.partial,
         snapshots=len(metrics),feature_bank=digest(OLD/'bank.csv'),states=len(bank),
         train_episodes=int(bank[bank.split=='train'].episode_seed.nunique()),
         test_episodes=int(bank[bank.split=='test'].episode_seed.nunique()),
         hashes={k:digest(DIR/k) for k in ('by_seed.csv','untrained.csv','mean.csv')}))
    print('unique snapshots',metrics.sha256.nunique(),'untrained',round(baseline.r2_swing_steps.mean(),4))
    print(summary[summary.block.eq(0)][['cohort','arm','r2_swing_steps','q_mean','align_balanced']].round(4).to_string(index=False))


if __name__=='__main__':
    main()
