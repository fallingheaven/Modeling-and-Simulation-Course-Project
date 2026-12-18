"""Validate supplemental training records and evaluate retained snapshots without updating."""
import argparse
from functools import lru_cache
import numpy as np
import pandas as pd

from analyze_prompt_runs import score_labels
from analyze_step5_features import model_steps
from dataset_utils import transition_corpus_sha256
from evaluate_improvements import legacy_fixed, refs, summarize
from experiment_state import atomic_csv
from improvement_data import ROOT, OUT, SEEDS, dest, checked_offline, combine
from mountaincar_jev_score import batch
from prompt_pair import digest,read,save,rows,ensure
from run_step5_boundary import DEVICE,initial_state,enforce_environment
from step5_metrics import same_model
from train import ExperimentConfig,load_pretrained_ddqn
from train_followups import (ARMS, MORE, EXTENDED, HEAD, TEACHER, OBJECTIVES, allowed, data_source,
                             finished,length,local)
from train_teacher14 import events


@lru_cache(maxsize=1)
def demo_reference():
    d=combine([batch(1),batch(2)])
    return {'held_out':(d['observations'],d['actions']),
            'common_last_10':(d['observations'][d['episodes']>20],d['actions'][d['episodes']>20])}


def header(arm,seed):
    out=local(arm,seed)
    p=out/'run'
    values=finished(arm,seed)
    before=read(p/'provenance.json')
    fp=before['fingerprint']
    ensure(fp['runner']==digest(ROOT/'train_followups.py') and fp['seed']==seed and fp['arm']==arm
           and fp['objective']==OBJECTIVES.get(arm,'td') and fp['fmt']=='author_shift','settings')
    ensure(all(digest(ROOT/k)==v for k,v in {**fp['files'],**fp['dependencies']}.items()),'implementation')
    beforeA=read(((dest('A',seed) if seed in SEEDS else local('A',seed)/'run')/'provenance.json'))
    ensure(before['buffer_count']==0 and before['start_step']==(0 if arm in HEAD else 3000)
           and all(before[k]==beforeA[k] for k in ('start_rng','ready_rng')),'unpaired RNG or replay')
    data=data_source(arm)
    ensure(transition_corpus_sha256(data)==fp['corpus'] and data.transition_count==fp['transitions'],'inputs')
    prefix=[] if arm in HEAD else [-v for v in data.episode_lengths]
    np.testing.assert_array_equal(before['initial_returns'],prefix)
    np.testing.assert_array_equal([float(r['reward']) for r in rows(p/'curve.csv') if r['phase']=='prefix'],prefix)
    p0=p/'models/b0.d3'
    ensure(digest(p0)==before['start_model_sha256'],'initial weights')
    same_model(p0,p/'models/b1.d3')
    changed=None
    if arm in HEAD:
        raw=read(local('Raw',seed)/'run/provenance.json')
        init=initial_state(p0)
        ensure(before['head_sha256']==raw['head_sha256'] and not init['optim']['state'],'fresh head and optimizer')
        if HEAD[arm]:
            src,_=checked_offline(HEAD[arm],seed)
            ensure(digest(src)==fp['source_sha256'],'transfer input')
            enc=initial_state(src)['q_funcs']
        else:
            enc=init['q_funcs']
        net=initial_state(local('Raw',seed)/'run/models/b0.d3')['q_funcs']
        for key,t in init['q_funcs'].items():
            wanted=enc[key] if '._encoder.' in key else net[key]
            ensure(t.equal(wanted) and t.equal(init['targ_q_funcs'][key]),'head or encoder weights')
    elif arm=='JSon':
        same_model(p0,dest('A',seed)/'models/b0.d3')
    else:
        q=out/'offline'
        offline=read(q/'provenance.json')
        ensure(offline['fingerprint']=={k:v for k,v in fp.items() if k!='initial_sha256'}
               and all(digest(q/f'model_{j}.d3')==v for j,v in offline['models'].items()),'offline provenance')
        same_model(p0,q/'model_3000.d3')
        ensure(offline['examples']==768000,'label count')
        if 'perm' in arm:
            changed=offline['changed']/offline['examples']
            ensure(0<changed<1,'missing altered labels')
        else:
            ensure(offline['changed']==0,'unexpected shuffle')
    counts=read(p/'accounting.json')
    ensure(sum(r['n'] for r in counts['counts'])==(58000 if arm=='JSon' else 0),'reward steps')
    ensure(256<=counts['offset']<=260,'warmup offset')
    ev=events(values)
    for k,i in ev.items():
        r=read(p/f'event_b{i}.json')
        ensure(k in r['names'] and r['model_sha256']==digest(p/f'models/b{i}.d3')
               and r['reward']==values[i-1],'event')
    return values,ev,counts['offset'],changed


def process(arm,seed,more=False):
    run=local(arm,seed)/'run'
    out=local(arm,seed)/'tests'
    out.mkdir(parents=True,exist_ok=True)
    scores,ev,offset,changed=header(arm,seed)
    end=length(arm)
    marks=[0,1,10,50,100,200,end]
    points=sorted(set(marks+list(ev.values())+([2,3,5,20,150,250] if more else [])))
    idx,control,ac=[],[],[]
    evaluated={}
    queries=demo_reference() if arm in TEACHER else refs('R' if arm=='Rperm' else 'A')
    for b in points:
        path=run/f'models/b{b}.d3'
        sha=digest(path)
        tag=dict(arm=arm,seed=seed,block=b,scheduled=int(b in marks),
                 first_event=int(b==ev.get('above_floor')),rolling_event=int(b==ev.get('rolling_170')))
        step=(0 if arm in HEAD else 3000)+max(0,200*b-offset)
        state=initial_state(path)
        ensure((model_steps(state) if state['optim']['state'] else 0)==step,'updates')
        idx.append(dict(**tag,sha256=sha,path=path.relative_to(ROOT).as_posix(),updates=step))
        if sha not in evaluated:
            m=load_pretrained_ddqn(path,DEVICE)
            ensure(m.config.target_update_interval==200,'target interval')
            frame=legacy_fixed(m,sha)
            decisions={key:np.asarray(m.predict(x)).reshape(-1) for key,(x,_) in queries.items()}
            evaluated[sha]=(frame,decisions)
        frame,decisions=evaluated[sha]
        control.append(frame.assign(**tag))
        for split,(_,a) in queries.items():
            ac.append(dict(**tag,split=split,always_right=float((a==2).mean()),
                          **score_labels(a,decisions[split])))
    full=pd.concat(control,ignore_index=True)
    fixed=full.groupby('block').success.sum().to_dict()
    rec=dict(arm=arm,seed=seed,blocks=end,**summarize(scores,ev),fixed0=int(fixed[0]),
             fixedend=int(fixed[end]),fixedfirst=int(fixed[ev['above_floor']]) if 'above_floor' in ev else None,
             changed=changed)
    hashes={}
    for name,df in [('models',pd.DataFrame(idx)),('fixed',full),('actions',pd.DataFrame(ac))]:
        file=out/(name+'.csv')
        atomic_csv(file,df)
        hashes[name]=digest(file)
    save(out/'summary.json',dict(**rec,files=hashes,source=digest(run/'curve.csv'),extended_marks=more,
                                 evaluator=digest(ROOT/'evaluate_followups.py')))
    print('RESULT',rec,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arms',nargs='+',choices=ARMS)
    p.add_argument('--new',action='store_true')
    p.add_argument('--ready',action='store_true')
    p.add_argument('--more',action='store_true')
    a=p.parse_args()
    enforce_environment(ExperimentConfig(device='cuda'))
    for arm in a.arms:
        for seed in MORE if a.new else SEEDS:
            folder=local(arm,seed)
            stat=folder/'run/progress.json'
            if a.ready and (not stat.exists() or read(stat)['status']!='complete'):
                continue
            p=folder/'tests/summary.json'
            if p.exists():
                m=read(p)
                if (m['evaluator']==digest(ROOT/'evaluate_followups.py') and
                    (not a.more or m['extended_marks'])):
                    ensure(m['source']==digest(folder/'run/curve.csv') and
                           all(v==digest(p.parent/(k+'.csv')) for k,v in m['files'].items()),'changed test')
                    continue
            process(arm,seed,a.more)


if __name__=='__main__':
    main()
