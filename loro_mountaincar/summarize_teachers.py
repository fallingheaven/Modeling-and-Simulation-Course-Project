"""Compare teaching data under common definitions; preserve the 32B truncation caveat."""
import argparse
from pathlib import Path
import gymnasium as gym
import numpy as np
import pandas as pd
from analyze_teacher_lookup import evaluate
from improvement_data import group, selected, combine, data_for, OUT, AB, IMPORTED, ROOT
from mountaincar_jev_score import batch, clipped, FOLDER
from prompt_pair import corpus,digest,save,rows,table,read,ensure
from dataset_utils import transition_corpus_sha256

DEST=OUT/'teachers'
SOURCES=['A','B','C14','F','P','Z','R','JSdemo','JSeq']


def data(source):
    if source=='R':
        return [data_for('R')]
    if source=='F':
        d,x=selected()
        table(DEST/'selection.csv',x)
        return [corpus(d)]
    if source=='JSeq':
        return [clipped()]
    return [corpus(batch(i) if source=='JSdemo' else group(source,i)) for i in range(3)]


def episodes(source,groups):
    records=[]
    i=0
    for batchno,d in enumerate(groups):
        start=0
        for length in d.episode_lengths:
            sl=slice(start,start+length)
            x,a,y=d.observations[sl],d.actions[sl],d.next_observations[sl]
            m=x[:,1]<0
            r=x[:,1]>0
            i+=1
            records.append(dict(arm=source,episode=i,train=int(batchno==0),length=length,
                    success=int(y[-1,0]>=.5 and y[-1,1]>=0),max_x=float(max(x[0,0],y[:,0].max())),
                    speed=float(np.abs(y[:,1]).max()),left=int((a==0).sum()),right=int((a==2).sum()),
                    coast=int((a==1).sum()),moving_left=int(m.sum()),push_left=int((m&(a==0)).sum()),
                    moving_right=int(r.sum()),push_right=int((r&(a==2)).sum()),
                    first=int(a[0]),zero_speed=int((x[:,1]==0).sum())))
            start+=length
    ensure(len(records)==(10 if source in ('F','JSeq') else 30),'episode count')
    return records


def old_lookup(source,fmt):
    if source in ('A','B','C14'):
        root=IMPORTED if source=='C14' else AB
        path=root/'teachers/lookup.csv'
        row=next(r for r in rows(path) if r['keys']==fmt and r['arm']==('C' if source=='C14' else source))
        return int(row['reached']),float(row['mean_steps'])
    if source=='R':
        rec=rows(ROOT/'results/teacher_prefix/lookup_summary.csv')
        row=next(r for r in rec if r['arm']=='32b' and r['timing']==fmt and
                r['split']=='check' and r['episodes']=='30' and r['k']=='5' and r['per_episode']=='100')
        return int(row['reached']),float(row['mean_capped_steps'])


def vote(source,d,fmt):
    prior=old_lookup(source,fmt)
    if prior is not None:
        return prior
    file=DEST/f'{source}_{fmt}.csv'
    key=dict(corpus=transition_corpus_sha256(d),code=digest(ROOT/'analyze_teacher_lookup.py'),
             evaluator=digest(Path(__file__)),fmt=fmt)
    if not file.exists() or not file.with_suffix('.json').exists() or read(file.with_suffix('.json'))!=dict(
        **key,sha256=digest(file)):
        envs=[gym.make('MountainCar-v0') for _ in range(64)]
        xy=d.next_observations if fmt=='author_shift' else d.observations
        try:
            trials=list(evaluate(envs,np.column_stack([xy,d.actions]),5,range(940000,940320)))
        finally:
            for env in envs:
                env.close()
        table(file,sorted(trials,key=lambda r:r['seed']))
        save(file.with_suffix('.json'),dict(**key,sha256=digest(file)))
    d0=pd.read_csv(file)
    np.testing.assert_array_equal(d0.seed,np.arange(940000,940320))
    return int(d0.reached.sum()),float(d0.steps.mean())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    out,summary,cost=[],[],[]
    for s in SOURCES:
        if s in ('Z','P') and args.partial and not (OUT/'collection'/s/f'{s}2.json').exists():
            continue
        sets=data(s)
        rec=episodes(s,sets)
        out.extend(rec)
        train=sets[0]
        tt=pd.DataFrame(rec)
        lookup={}
        for fmt in ('standard','author_shift'):
            count,avg=vote(s,train,fmt)
            lookup['lookup_'+fmt]=count
            lookup['mean_steps_'+fmt]=avg
        for split,sel in [('train',tt[tt.train.eq(1)]),('all',tt)]:
            info=dict(arm=s,split=split,episodes=len(sel),steps=int(sel.length.sum()),
                      reached=int(sel.success.sum()),peak_x=sel.max_x.mean(),speed=sel.speed.mean(),
                      left=int(sel.left.sum()),coast=int(sel.coast.sum()),right=int(sel.right.sum()),
                      left_when_left=int(sel.push_left.sum()),moving_left=int(sel.moving_left.sum()),
                      right_when_right=int(sel.push_right.sum()),moving_right=int(sel.moving_right.sum()),
                      p_left=sel.push_left.sum()/sel.moving_left.sum(),p_right=sel.push_right.sum()/sel.moving_right.sum(),
                      first_right=int((sel['first']==2).sum()),zero_speed=int(sel.zero_speed.sum()))
            if s in ('A','B','C14') and split=='train':
                check=next(r for r in rows((IMPORTED if s=='C14' else AB)/'teachers/summary.csv')
                    if r['arm']==('C' if s=='C14' else s) and r['split']=='train')
                np.testing.assert_allclose([info['p_left'],info['p_right'],info['peak_x']],
                    [float(check[k]) for k in ('left_if_left','right_if_right','avg_peak')],atol=1e-6)
            summary.append(dict(**info,**{k:(v if split=='train' else '') for k,v in lookup.items()}))
        seconds=None
        nroll=0
        if s in ('A','B','C14','F'):
            f=IMPORTED if s=='C14' else AB
            label={'C14':'C','F':'A'}.get(s,s)
            seconds=sum(float(r['seconds']) for r in rows(f/'teachers/costs.csv')
                        if r['arm']==label and int(r['group'])<(2 if s=='F' else 1))
            nroll=20 if s=='F' else 10
        elif s in ('Z','P'):
            seconds=read(OUT/f'collection/{s}/{s}0.json')['seconds']
            nroll=10
            if s=='P':
                digits=pd.concat([pd.read_csv(OUT/f'collection/P/P{j}_steps.csv') for j in range(3)])
                save(DEST/'digit_mass.json',dict(n=len(digits),median=float(digits.digit_mass.median()),
                     q95=float(digits.digit_mass.quantile(.95)),maximum=float(digits.digit_mass.max())))
        cost.append(dict(arm=s,training_samples=len(train.actions),generator_episodes_required=nroll,
                    seconds_for_training_data=seconds,extra_simulator_steps=(len(train.actions)*3 if s=='JSdemo' else 0),
                    reused=(s in ('A','B','C14','R','F','JSeq'))))
        print(s,len(train.actions),lookup,flush=True)
    for key,records in [('summary',summary),('episodes',out),('costs',cost)]:
        table(DEST/f'{key}.csv',records)


if __name__=='__main__':
    main()
