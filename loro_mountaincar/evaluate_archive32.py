"""Audit 32B follow-ups. Keep matched 7B, holdout, transfer and unseen seeds separate."""
import argparse
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd

from analyze_prompt_runs import score_labels
from analyze_step5_features import model_steps
from audit_step6_cache import load_corpus
from evaluate_improvements import legacy_fixed
from experiment_state import atomic_csv
from improvement_data import (SEEDS,ROOT,OUT,STEP6,checked_offline,dest,complete)
from prompt_pair import read,save,ensure,digest
from run_step5_boundary import initial_state,DEVICE,enforce_environment
from step5_metrics import same_model
from summarize_improvements import metrics
from train import load_pretrained_ddqn,ExperimentConfig
from train_archive32 import (V,ARMS,CHECK,HEADS,MATCH,SMALL,get_cfg,folder,run_path,height,seeds,checked,
                             train_set,reused)
from train_teacher14 import events

BASE=V/'analysis'


@lru_cache(maxsize=4)
def query(label):
    if label=='held_out':
        d=load_corpus('32b',30)
        return d.observations[1000:],d.actions[1000:]
    d=train_set('M7' if label=='7b' else 'RBC')
    return d.observations,d.actions


def audit(arm,s):
    y=checked(arm,s)
    p=run_path(arm,s)
    cfg,d,fp=get_cfg(arm,s)
    rec=read(p/'provenance.json')
    expected=0 if arm in HEADS else 3000
    ensure(rec['start_step']==expected and rec['buffer_count']==0 and
           rec['initial_returns']==([] if arm in HEADS else [-100.]*cfg.pretrain_episodes),'initial config')
    start=p/'models/b0.d3'
    same_model(start,p/'models/b1.d3')
    ensure(rec['start_model_sha256']==digest(start),'starting checkpoint')
    ref=(run_path('R',s) if arm in CHECK else dest('R',s))/'provenance.json'
    if ref.exists():
        orig=read(ref)
        ensure(all(rec[k]==orig[k] for k in ('ready_rng','start_rng')),'different online randomness')
    changed=None
    if reused(arm,s):
        path=STEP6/'pretraining/32b_10'
        before=read(path/'provenance.json')
        ensure(before['fingerprint']['transition_corpus_sha256']==fp['corpus'] and
               before['models']['3000']['sha256']==digest(path/'model_3000.d3'),'archive reuse')
        same_model(path/'model_3000.d3',start)
        offset=258
    else:
        if arm not in HEADS:
            path=folder(arm,s)/'offline'
            meta=read(path/'provenance.json')
            ensure(meta['fingerprint']==fp and all(digest(path/f'model_{k}.d3')==v for k,v in
                   meta['models'].items()),'offline files')
            original=path/'model_3000.d3'
            same_model(original,start)
            if arm=='RBCperm':
                changed=meta['changed']/meta['examples']
                ensure(0<changed<1,'label permutation')
        else:
            original,_=checked_offline(arm[4:],s)
            init=initial_state(start)
            enc=initial_state(original)['q_funcs']
            ensure(not init['optim']['state'],'optimizer reset')
            for name,v in init['q_funcs'].items():
                ensure(v.equal(init['targ_q_funcs'][name]),'target reset')
                if '._encoder.' in name:
                    ensure(v.equal(enc[name]),'encoder transplant')
        ensure(rec['fingerprint']==dict(fp,initial_sha256=digest(original)),'provenance mismatch')
        offset=read(p/'schedule.json')['offset']
    ev=events(y)
    for k,i in ev.items():
        if not reused(arm,s):
            tag=read(p/f'event_b{i}.json')
            ensure(k in tag['names'] and tag['model_sha256']==digest(p/f'models/b{i}.d3') and
                   tag['reward']==y[i-1],'event mismatch')
    return y,ev,offset,changed


def process(arm,s):
    y,ev,offset,changed=audit(arm,s)
    p=run_path(arm,s)
    dest0=folder(arm,s)/'tests'
    dest0.mkdir(parents=True,exist_ok=True)
    last=len(y)
    scheduled=[0,1,10,50,100,200,270,last]
    label='held_out' if arm in SMALL else '7b' if arm in MATCH else '32b'
    x,actions=query(label)
    index=[]; ctrl=[]; scores=[]
    cache={}
    for b in sorted(set(scheduled+list(ev.values()))):
        path=p/f'models/b{b}.d3'
        sha=digest(path)
        weights=initial_state(path)
        count=0 if not weights['optim']['state'] else model_steps(weights)
        ensure(count==(0 if arm in HEADS else 3000)+max(0,200*b-offset),'Adam step')
        tag=dict(arm=arm,seed=s,block=b,scheduled=int(b in scheduled),
                 first_event=int(b==ev.get('above_floor')),rolling_event=int(b==ev.get('rolling_170')))
        index.append(dict(**tag,path=path.relative_to(ROOT).as_posix(),sha256=sha,updates=count))
        if sha not in cache:
            m=load_pretrained_ddqn(path,DEVICE)
            ensure(m.config.target_update_interval==200,'online sync')
            pred=m.predict(x).reshape(-1)
            cache[sha]=legacy_fixed(m,sha),score_labels(actions,pred)
        frame,labels=cache[sha]
        ctrl.append(frame.assign(**tag))
        scores.append(dict(**tag,split='held_out' if arm in SMALL else 'training_only',
                           always_right=float(np.mean(actions==2)),**labels))
    df=pd.concat(ctrl,ignore_index=True)
    n=df.groupby('block').success.sum().to_dict()
    record=dict(arm=arm,seed=s,blocks=len(y),**metrics(y),mean270=float(np.mean(y[:270])),
          fixed0=int(n[0]),fixedend=int(n[last]),fixed270=int(n[270]),
          fixedfirst=n.get(ev.get('above_floor')),changed=changed)
    checks={}
    for k,frame in [('fixed',df),('actions',pd.DataFrame(scores)),('models',pd.DataFrame(index))]:
        f=dest0/f'{k}.csv'
        atomic_csv(f,frame)
        checks[k]=digest(f)
    save(dest0/'summary.json',dict(**record,evaluator=digest(Path(__file__)),files=checks,
                                  source=digest(p/'curve.csv')))
    print('RESULT',arm,s,round(record['avg'],3),record['fixed0'],record['fixedend'],flush=True)


def aggregate(partial):
    BASE.mkdir(exist_ok=True,parents=True)
    byseed=[]; actions=[]; models=[]; curves=[]; fixed=[]; missing=[]
    for a in ARMS:
        for s in seeds(a):
            dst=folder(a,s)/'tests'
            tag=dst/'summary.json'
            if not tag.exists():
                missing.append(f'{a}_{s}')
                continue
            rec=read(tag)
            ensure(digest(run_path(a,s)/'curve.csv')==rec['source'] and
                  all(digest(dst/f'{k}.csv')==v for k,v in rec['files'].items()),'test digest')
            y=checked(a,s,deep=not partial)
            ensure(np.isclose(rec['avg'],np.mean(y)),'score')
            byseed.append({k:v for k,v in rec.items() if k not in ('files','source','evaluator')})
            for b,v in enumerate(y,1):
                curves.append(dict(arm=a,seed=s,block=b,reward=v))
            df=pd.read_csv(dst/'fixed.csv')
            for b,g in df.groupby('block'):
                np.testing.assert_array_equal(g.eval_seed,np.arange(100000,100064))
                fixed.append(dict(arm=a,seed=s,block=b,n=len(g),reached=int(g.success.sum()),mean=g.reward.mean()))
            actions.append(pd.read_csv(dst/'actions.csv'))
            models.append(pd.read_csv(dst/'models.csv'))
    if not partial:
        ensure(not missing,'missing '+str(missing[:5]))
        for s in SEEDS:
            keys=[read(run_path(arm,s)/'provenance.json')['head'] for arm in HEADS]
            ensure(len(set(keys))==1,'head')
        for s in seeds('R'):
            for k in ('start_rng','ready_rng'):
                ensure(len({read(run_path(a,s)/'provenance.json')[k] for a in CHECK})==1,'RNG')
    if not byseed:
        return
    df=pd.DataFrame(byseed)
    summary=[]
    for a,g in df.groupby('arm',sort=False):
        summary.append(dict(arm=a,n=len(g),avg=g.avg.mean(),sd=g.avg.std(),median=g.avg.median(),
                 early=g.early.sum(),evals=g.blocks.sum(),n170=g.rolling170.notna().sum(),
                 first_median=g['first'].dropna().median() if g['first'].notna().any() else None,
                 last50=g.last50.mean(),mean270=g.mean270.mean(),fixed0=g.fixed0.sum(),
                 fixedend=g.fixedend.sum(),fixed270=g.fixed270.sum(),changed=g.changed.mean()))
    data=pd.DataFrame(summary)
    dsets=dict(by_seed=df,by_arm=data,online=pd.DataFrame(curves),models=pd.concat(models,ignore_index=True),
               actions=pd.concat(actions,ignore_index=True),fixed=pd.DataFrame(fixed))
    manifest={}
    for k,d in dsets.items():
        file=BASE/f'{k}.csv'
        atomic_csv(file,d)
        manifest[k]=digest(file)
    save(BASE/'audit.json',dict(files=manifest,missing=missing,expected=5*len(ARMS),
                                evaluator=digest(Path(__file__)),deep=not partial))
    print(data[['arm','n','avg','early','n170','fixed0','fixedend']].round(3).to_string(index=False))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    cli.add_argument('--partial',action='store_true')
    args=cli.parse_args()
    enforce_environment(ExperimentConfig(device='cuda'))
    for a in args.arms:
        for s in seeds(a):
            path=run_path(a,s)/'progress.json'
            if args.partial and (not path.is_file() or read(path)['status']!='complete'):
                continue
            f=folder(a,s)/'tests/summary.json'
            if not f.exists() or read(f)['evaluator']!=digest(Path(__file__)):
                process(a,s)
    aggregate(args.partial)


if __name__=='__main__':
    main()
