"""Collect native-reward curves and paired effects. Never count prefix or later windows."""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_state import atomic_csv
from improvement_data import (OUT, ROOT, SEEDS, dest, horizon, complete, old)
from prompt_pair import save, read, digest, ensure
from train_followups import MORE,EXTENDED,HEAD,local,finished,length

ANALYSIS=OUT/'analysis'
MAIN=('A','B','C14','D','BC','F','S','T','Z','P','R','RD','RBC')
SUPP=('Dperm','BCperm','Rperm','JSdemo','JSeq','JSoff','JSon','JSD','JSBC','Raw','HeadA','HeadD','HeadBC')
ORDER=MAIN+SUPP
REFERENCES={'R':'R','RD':'R','RBC':'R','Rperm':'RD','JSD':'JSdemo','JSBC':'JSdemo',
            'Dperm':'D','BCperm':'BC','HeadA':'Raw','HeadD':'HeadA','HeadBC':'HeadA','Raw':'Raw'}
OPTIONAL=('J','Zeq','Peq','Jeq')
SHORT_NAMES={'A':'7B 原版','B':'蓄力提示','C14':'换成 14B','D':'加动作监督','BC':'行为克隆',
             'F':'筛选示范','S':'动作前状态','T':'目标间隔 1,000','Z':'零速写静止','P':'首位数字三选一',
             'R':'32B 原版','RD':'32B 加监督','RBC':'32B 行为克隆','Dperm':'错位动作监督',
             'BCperm':'错位行为克隆','Rperm':'32B 错位监督','JSdemo':'试算示范','JSeq':'等长 7B',
             'JSoff':'离线打分','JSon':'在线打分','JSD':'试算示范加监督','JSBC':'试算示范克隆',
             'Raw':'完全从头','HeadA':'原版换头','HeadD':'加监督换头','HeadBC':'克隆换头'}


def all_cases():
    for arm in ORDER:
        for seed in SEEDS:
            yield arm,seed
    for arm in EXTENDED:
        for seed in MORE:
            yield arm,seed
    for a in OPTIONAL:
        if (dest(a,SEEDS[0])/'progress.json').exists():
            for seed in SEEDS:
                yield a,seed


def paths(arm,seed):
    if seed in SEEDS and arm in MAIN+OPTIONAL:
        return dest(arm,seed),OUT/'tests'/f'{arm}_{seed}',horizon(arm),'core'
    return local(arm,seed)/'run',local(arm,seed)/'tests',length(arm),'confirm' if seed in MORE else 'supplement'


def metrics(scores):
    x=np.asarray(scores)
    above=np.flatnonzero(x>-200)
    total=np.convolve(x,np.ones(10),'valid')
    hit=np.flatnonzero(total>=-1700)
    best=int(np.argmax(total))
    return dict(avg=x.mean(),early=len(above),first=int(above[0]+1) if len(above) else None,
                rolling170=int(hit[0]+10) if len(hit) else None,roll_windows=int((total>=-1700).sum()),
                last50=x[-50:].mean(),early_last50=int((x[-50:]>-200).sum()),
                first50=x[:50].mean(),last10=x[-10:].mean(),max10=total[best]/10,best10_block=best+10)


def endpoints(arm,seed,y,rec,base,full):
    p=base/'summary.json'
    stats=read(p)
    where=paths(arm,seed)[0]
    ensure(digest(where/'curve.csv')==stats['source'] and all(
        digest(base/f'{k}.csv')==v for k,v in stats['files'].items()),'tests manifest')
    ensure([stats[k] for k in ('arm','seed','blocks')]==[arm,seed,len(y)],'test identity')
    for key in ['avg','first','early','rolling170','last50','max10','early_last50','last10']:
        if stats[key] is None or rec[key] is None:
            ensure(stats[key]==rec[key],key)
        else:
            ensure(abs(stats[key]-rec[key])<1e-8,key)
    df=pd.read_csv(base/'fixed.csv')
    models=pd.read_csv(base/'models.csv')
    ensure(set(df.block)==set(models.block),'fixed times')
    if full:
        for row in models.itertuples():
            ensure(digest(ROOT/row.path)==row.sha256,'snapshot digest '+str(row.path))
    fixed=[]
    for b,d in df.groupby('block'):
        np.testing.assert_array_equal(d.eval_seed,np.arange(100000,100064))
        np.testing.assert_array_equal(d.left+d.coast+d.right,-d.reward)
        stars=dict(scheduled=int(d.scheduled.iloc[0]),first_event=int(d.first_event.iloc[0]),
                   rolling_event=int(d.rolling_event.iloc[0]))
        fixed.append(dict(arm=arm,seed=seed,block=b,**stars,reached=int(d.success.sum()),mean=d.reward.mean(),
                     mean_peak=d.peak.mean(),left=int(d.left.sum()),coast=int(d.coast.sum()),right=int(d.right.sum())))
    idx={row['block']:row['reached'] for row in fixed}
    ensure(idx[0]==idx[1]==stats['fixed0'] and idx[len(y)]==stats['fixedend'] and
           idx.get(rec['first'])==stats['fixedfirst'],'inconsistent fixed counts')
    rec.update(fixed0=idx[0],fixedend=idx[len(y)],fixedfirst=idx.get(rec['first']),
               fixedrolling=idx.get(rec['rolling170']),changed=stats.get('changed'))
    rates=pd.read_csv(base/'actions.csv')
    ensure((rates.arm==arm).all() and (rates.seed==seed).all(),'labels')
    return models,fixed,rates


def byarm(summary):
    groups=[]
    for (cohort,arm),s in summary.groupby(['cohort','arm'],sort=False):
        own=s.dropna(subset=['fixedend'])
        first=s['first'].dropna()
        reached=s['rolling170'].dropna()
        groups.append(dict(cohort=cohort,arm=arm,n=len(s),blocks=int(s.blocks.iloc[0]),avg=s.avg.mean(),
              sd=s.avg.std(),median=s.avg.median(),early=int(s.early.sum()),evals=int(s.blocks.sum()),
              improved=int(s.early.gt(0).sum()),n170=len(reached),first_median=first.median() if len(first) else None,
              hit_median=reached.median() if len(reached) else None,first50=s.first50.mean(),last50=s.last50.mean(),
              last10=s.last10.mean(),n_last10_170=int(s.last10.ge(-170.).sum()),models=len(own),
              fixed0=int(own.fixed0.sum()) if len(own) else None,fixedend=int(own.fixedend.sum()) if len(own) else None,
              tests=64*len(own),any_end=int(own.fixedend.gt(0).sum()) if len(own) else None,
              full_end=int(own.fixedend.eq(64).sum()) if len(own) else None,
              changed=own.changed.mean() if len(own) else None))
    return pd.DataFrame(groups)


def paired(summary):
    records=[]
    for cohort,subset in summary.groupby('cohort',sort=False):
        index=subset.set_index('arm')
        extra=[('BC','D'),('RBC','RD'),('Dperm','A'),('BCperm','A'),('Rperm','R'),
               ('JSdemo','JSeq'),('JSBC','JSD'),('HeadBC','HeadD'),('HeadD','Raw'),('HeadBC','Raw')]
        tests=[(a,REFERENCES.get(a,'A')) for a in index.index.unique()]+extra
        for arm,ref in tests:
            if arm==ref or arm not in index.index or ref not in index.index:
                continue
            u=index.loc[[arm]].set_index('seed')
            v=index.loc[[ref]].set_index('seed')
            for seed in u.index.intersection(v.index):
                a,b=u.loc[seed],v.loc[seed]
                ensure(a.blocks==b.blocks,'unequal exposure')
                records.append(dict(cohort=cohort,arm=arm,ref=ref,seed=seed,delta=a.avg-b.avg,
                    delta_first50=a.first50-b.first50,delta_last50=a.last50-b.last50,delta_early=a.early-b.early,
                    delta_fixed0=a.fixed0-b.fixed0,delta_fixedend=a.fixedend-b.fixedend))
    diff=pd.DataFrame(records)
    agg=[]
    for (cohort,arm,ref),s in diff.groupby(['cohort','arm','ref'],sort=False):
        agg.append(dict(cohort=cohort,arm=arm,ref=ref,n=len(s),delta=s.delta.mean(),
            median=s.delta.median(),sd=s.delta.std(),wins=int(s.delta.gt(0).sum()),
            ties=int(s.delta.eq(0).sum()),losses=int(s.delta.lt(0).sum()),
            delta_first50=s.delta_first50.mean(),delta_last50=s.delta_last50.mean(),
            delta_early=s.delta_early.sum(),delta_fixed0=s.delta_fixed0.sum(min_count=len(s)),
            delta_fixedend=s.delta_fixedend.sum(min_count=len(s))))
    return diff,pd.DataFrame(agg)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    ANALYSIS.mkdir(parents=True,exist_ok=True)
    records=[]; curves=[]; model_table=[]; control=[]; action=[]; todo=[]
    for arm,seed in all_cases():
        folder,base,n,kind=paths(arm,seed)
        status=folder/'progress.json'
        stat=read(status) if status.exists() else dict(status='not_started',completed=0)
        key=dict(cohort='confirm' if kind=='confirm' else 'initial',kind=kind,arm=arm,seed=seed,blocks=n)
        if stat['status']!='complete':
            todo.append(dict(**key,status=stat['status'],completed=stat['completed']))
            continue
        vals=(complete(arm,seed,deep=not a.partial) if kind=='core' else finished(arm,seed,deep=not a.partial))
        ensure(len(vals)==n and seed+10000==stat['online_seed'],'wrong schedule')
        rec=dict(**key,**metrics(vals),fixed0=np.nan,fixedend=np.nan,fixedfirst=np.nan,
                 fixedrolling=np.nan,changed=np.nan,curve_sha256=stat['curve_sha256'])
        if (base/'summary.json').exists():
            m,f,ac=endpoints(arm,seed,vals,rec,base,not a.partial)
            model_table.append(m); control.extend(f); action.append(ac)
        else:
            todo.append(dict(**key,status='pending_evaluation',completed=n))
        records.append(rec)
        for i,value in enumerate(vals,1):
            curves.append(dict(**key,block=i,reward=value))
    if not a.partial:
        ensure(not todo,'unfinished '+str(todo[:8]))
    summary=pd.DataFrame(records)
    scores=byarm(summary)
    diff,agg=paired(summary)
    frames=dict(by_seed=summary,by_arm=scores,online=pd.DataFrame(curves),fixed=pd.DataFrame(control),
                actions=pd.concat(action,ignore_index=True),models=pd.concat(model_table,ignore_index=True),
                pairs=diff,effects=agg,pending=pd.DataFrame(todo,columns=['cohort','kind','arm','seed','blocks','status','completed']))
    hashes={}
    for k,frame in frames.items():
        file=ANALYSIS/f'{k}.csv'
        atomic_csv(file,frame)
        hashes[k]=digest(file)
    save(ANALYSIS/'manifest.json',dict(complete=not todo,deep=not a.partial,files=hashes,
        training_runs=len(summary),tests=int(scores.models.sum()),pending=len(todo),
        reused=sum(int(k['kind']=='core' and old(k['arm'],k['seed'])) for k in records),
        code=digest(Path(__file__))))
    print(scores[['cohort','arm','n','avg','early','n170','fixed0','fixedend','tests']].round(3).to_string(index=False))
    print('remaining',len(todo))


if __name__=='__main__':
    main()
