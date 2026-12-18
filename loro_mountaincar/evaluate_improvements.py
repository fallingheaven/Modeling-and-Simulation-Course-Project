"""Read-only control tests: exact legacy greedy evaluation and labelled action checks."""
import argparse
from functools import lru_cache
import numpy as np
import pandas as pd
import torch

from analyze_prompt_runs import score_labels
from analyze_step5_features import model_steps
from compare_pretrain_repeats import fixed_start_results
from experiment_state import atomic_csv
from improvement_data import (ARMS, ARCHIVE, OUT, WORK, STEP6, ROOT, INPUT, SEEDS, data_for,
                           dest, horizon, checked_offline, complete, group, combine, code, old)
from prompt_pair import digest, ensure, save, read, rows
from run_step5_boundary import enforce_environment, DEVICE, initial_state
from step5_metrics import same_model
from train import ExperimentConfig, load_pretrained_ddqn
from train_teacher14 import events
from dataset_utils import transition_corpus_sha256

SPLITS=('held_out','common_last_10')


@lru_cache(maxsize=12)
def refs(source):
    if source=='R':
        d=data_for('R')
        return {'training_only':(d.observations,d.actions)}
    j=2 if source=='F' else 1
    src='A' if source=='F' or source.endswith('eq') else source
    d=combine([group(src,i) for i in range(j,3)])
    return {'held_out':(d['observations'],d['actions']),
            'common_last_10':(d['observations'][d['episodes']>20],d['actions'][d['episodes']>20])}


def audited(arm,seed):
    base=dest(arm,seed)
    scores=complete(arm,seed)
    p,offline=checked_offline(arm,seed)
    fp=offline['fingerprint']
    data=data_for(arm)
    ensure(fp.get('corpus',fp.get('transition_corpus_sha256'))==transition_corpus_sha256(data),
           'training corpus '+str(p))
    np.testing.assert_array_equal(offline['returns'],-np.array(data.episode_lengths))
    before=read(base/'provenance.json')
    a=read(dest('A',seed)/'provenance.json')
    ensure(before['start_step']==3000 and before['buffer_count']==0 and
           all(before[k]==a[k] for k in ['ready_rng','start_rng']),'online init')
    ensure(before['fingerprint']['initial_sha256']==digest(p) and
           before['start_model_sha256']==digest(base/'models/b0.d3'),'initial hash')
    ensure(all(digest(ROOT/file)==sha for file,sha in fp['files'].items()),'engine changed')
    if not old(arm,seed):
        f=before['fingerprint']
        ensure(f['method']==code(arm) and f['runner']==digest(ROOT/'train_improvements.py')
               and f['offline_sha256']==digest(p.parent/'provenance.json')
               and all(digest(ROOT/k)==v for k,v in f['dependencies'].items()),'runner provenance')
    same_model(base/'models/b0.d3',p)
    same_model(base/'models/b0.d3',base/'models/b1.d3')
    np.testing.assert_array_equal(before['initial_returns'],offline['returns'])
    rr=rows(base/'curve.csv')
    np.testing.assert_array_equal([float(r['reward']) for r in rr if r['phase']=='prefix'],offline['returns'])
    np.testing.assert_array_equal([int(r['point']) for r in rr],np.arange(1,301))
    ev=events(scores)
    if not old(arm,seed):
        for what,i in ev.items():
            info=read(base/f'event_b{i}.json')
            ensure(what in info['names'] and info['model_sha256']==digest(base/f'models/b{i}.d3')
                   and info['reward']==scores[i-1],'event time')
    return base,scores,ev


def legacy_fixed(model,sha):
    key=digest(ROOT/'compare_pretrain_repeats.py')
    for name in ['prompt_ab','teacher14','improvements']:
        p=ROOT/f'.runs/{name}/fixed/{sha}.csv'
        if p.exists() and p.with_suffix('.json').exists():
            meta=read(p.with_suffix('.json'))
            if meta.get('model')==sha and meta['code']==key and meta['table']==digest(p):
                d=pd.read_csv(p,float_precision='round_trip').rename(columns={'eval_seed':'seed'})
                break
    else:
        p=WORK/'fixed'/f'{sha}.csv'
        p.parent.mkdir(parents=True,exist_ok=True)
        d=fixed_start_results(model,'improvement').drop(columns='run')
        atomic_csv(p,d)
        save(p.with_suffix('.json'),dict(code=key,model=sha,device=DEVICE,table=digest(p)))
    np.testing.assert_array_equal(d.seed,np.arange(100000,100064))
    np.testing.assert_array_equal(d.left+d.coast+d.right,-d.reward)
    ensure(((d.reward==-200)|d.success).all() and d.success.dtype=='bool','invalid evaluation')
    return d.rename(columns={'seed':'eval_seed'})


def summarize(scores,ev):
    def wins(x):
        return sum(v>-200 for v in x)
    return dict(avg=float(np.mean(scores)),early=wins(scores),first=ev.get('above_floor'),
                rolling170=ev.get('rolling_170'),last50=float(np.mean(scores[-50:])),
                early_last50=wins(scores[-50:]),last10=float(np.mean(scores[-10:])),
                max10=float(max(np.convolve(scores,np.ones(10)/10,mode='valid'))))


def process(arm,seed,more=False):
    base,scores,ev=audited(arm,seed)
    out=OUT/'tests'/f'{arm}_{seed}'
    out.mkdir(parents=True,exist_ok=True)
    end=horizon(arm)
    marks=[0,1,10,50,100,200,end]
    if more and not old(arm,seed):
        marks.extend([2,3,5,20,150,250])
    points=sorted(set(marks+list(ev.values())))
    idx,control,ac=[],[],[]
    chunks={}
    teacher=refs(INPUT.get(arm,'A'))
    for b in points:
        path=base/f'models/b{b}.d3'
        if not path.exists() and old(arm,seed) and b not in marks:
            continue
        sha=digest(path)
        header=dict(arm=arm,seed=seed,block=b,scheduled=int(b in [0,1,10,50,100,200,end]),
                    first_event=int(b==ev.get('above_floor')),rolling_event=int(b==ev.get('rolling_170')))
        expected=3000+max(0,200*b-258)
        ensure(model_steps(initial_state(path))==expected,'Adam step')
        idx.append(dict(**header,sha256=sha,path=path.relative_to(ROOT).as_posix(),updates=expected))
        if sha not in chunks:
            model=load_pretrained_ddqn(path,DEVICE)
            ensure(model.config.target_update_interval==code(arm)['interval'],'target sync metadata')
            fixed=legacy_fixed(model,sha)
            pred={}
            for split,(x,a) in teacher.items():
                pred[split]=np.asarray(model.predict(x)).reshape(-1)
            chunks[sha]=(fixed,pred)
        fixed,pred=chunks[sha]
        control.append(fixed.assign(**header))
        for split,(_,actions) in teacher.items():
            ac.append(dict(**header,split=split,always_right=float((actions==2).mean()),
                           **score_labels(actions,pred[split])))
    full=pd.concat(control,ignore_index=True)
    confirm=full.groupby('block').success.sum().to_dict()
    rows0=dict(arm=arm,seed=seed,blocks=end,**summarize(scores,ev),
               fixed0=int(confirm[0]),fixedend=int(confirm[end]),
               fixedfirst=int(confirm[ev['above_floor']]) if ev.get('above_floor') in confirm else None)
    files={}
    for name,df in [('models',pd.DataFrame(idx)),('fixed',full),('actions',pd.DataFrame(ac))]:
        file=out/(name+'.csv')
        atomic_csv(file,df)
        files[name]=digest(file)
    save(out/'summary.json',dict(**rows0,files=files,source=digest(base/'curve.csv'),
           extended_marks=more,evaluator=digest(ROOT/'evaluate_improvements.py')))
    print('RESULT',rows0,flush=True)


def done(arm,seed,more=False):
    where=OUT/'tests'/f'{arm}_{seed}'
    p=where/'summary.json'
    if not p.exists():
        return False
    old0=read(p)
    if old0['evaluator']!=digest(ROOT/'evaluate_improvements.py') or (more and not old0['extended_marks']):
        return False
    ensure(old0['source']==digest(dest(arm,seed)/'curve.csv') and
           all(v==digest(where/(k+'.csv')) for k,v in old0['files'].items()),'changed evaluation inputs')
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arms',choices=ARMS,nargs='+')
    p.add_argument('--seeds',type=int,choices=SEEDS,nargs='+',default=SEEDS)
    p.add_argument('--more',action='store_true')
    p.add_argument('--ready',action='store_true')
    a=p.parse_args()
    enforce_environment(ExperimentConfig(device='cuda'))
    for arm in a.arms:
        for seed in a.seeds:
            p=dest(arm,seed)/'progress.json'
            if a.ready and (not p.exists() or read(p)['status']!='complete'):
                continue
            if not done(arm,seed,a.more):
                process(arm,seed,a.more)


if __name__=='__main__':
    main()
