"""Audit the extra 2 x 2 comparison, with a single new cell and 15 reused runs."""
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

from account_improvements import run_intervals
from analyze_prompt_runs import score_labels
from analyze_step5_features import model_steps
from compare_improvements import case_data, compare, summarize
from evaluate_improvements import legacy_fixed,refs
from experiment_state import atomic_csv
from improvement_data import ROOT,SEEDS
from prompt_pair import digest,read,save,ensure
from run_step5_boundary import initial_state,enforce_environment,DEVICE
from status_improvements import cases
from step5_metrics import same_model
from train import ExperimentConfig,load_pretrained_ddqn
from train_continuity import ARM,DIR,HORIZON,paths,verified
from train_followups import local
from train_teacher14 import events
from verify_improvements import measure


ARMS=('A','JSoff','JSon',ARM)
STANDARD=(0,1,10,50,100,200,HORIZON)
EXTRA=(2,3,5,20,150,250)


def process(s,y):
    p,t=paths(s)
    t.mkdir(exist_ok=True)
    stats=measure(y)
    hits=events(y)
    x,a=refs('A')['held_out']
    offset=read(p/'accounting.json')['offset']
    seen={}
    model_rows=[];fixed=[];actions=[]
    for b in sorted(set((*STANDARD,*EXTRA,*hits.values()))):
        path=p/f'models/b{b}.d3'
        sha=digest(path)
        mark=dict(arm=ARM,seed=s,block=b,scheduled=int(b in STANDARD),
                  first_event=int(b==stats['first']),rolling_event=int(b==stats['rolling170']))
        step=model_steps(initial_state(path))
        ensure(step==3000+max(0,200*b-offset),'optimizer counter')
        model_rows.append(dict(**mark,path=path.relative_to(ROOT).as_posix(),sha256=sha,updates=step))
        if sha not in seen:
            model=load_pretrained_ddqn(path,DEVICE)
            ensure(model.config.target_update_interval==200 and model.impl.device==DEVICE,'evaluation settings')
            seen[sha]=legacy_fixed(model,sha),score_labels(a,model.predict(x).reshape(-1))
        control,metrics=seen[sha]
        fixed.append(control.assign(**mark))
        actions.append(dict(**mark,split='held_out',always_right=float(np.mean(a==2)),**metrics))
    data=pd.concat(fixed,ignore_index=True)
    n=data.groupby('block').success.sum().to_dict()
    stats.update(fixed0=int(n[0]),fixedend=int(n[HORIZON]),fixedfirst=n.get(stats['first']))
    hashes={}
    for name,table in [('fixed',data),('models',pd.DataFrame(model_rows)),('actions',pd.DataFrame(actions))]:
        file=t/f'{name}.csv'
        atomic_csv(file,table)
        hashes[name]=digest(file)
    save(t/'summary.json',dict(arm=ARM,seed=s,blocks=HORIZON,**stats,source=digest(p/'curve.csv'),
         extended_marks=True,evaluator=digest(Path(__file__)),files=hashes))
    print(ARM,s,stats['avg'],n[0],n[10],n[HORIZON],flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verify',action='store_true')
    opts=cli.parse_args()
    if not opts.verify:
        enforce_environment(ExperimentConfig(device='cuda'))
    pool={(r[1],r[2]):case_data(r) for r in cases() if r[1] in ARMS and r[2] in SEEDS}
    ensure(len(pool)==15,'missing references')
    costs=[];curves=[]
    for s in SEEDS:
        p,t=paths(s)
        y=verified(s,True)
        same_model(p/'models/b0.d3',local('JSoff',s)/'run/models/b0.d3')
        same_model(p/'models/b0.d3',p/'models/b1.d3')
        meta=t/'summary.json'
        if not opts.verify and (not meta.exists() or read(meta)['evaluator']!=digest(Path(__file__))):
            process(s,y)
        ensure(read(meta)['evaluator']==digest(Path(__file__)),'test provenance')
        verified(s,True)
        pool[ARM,s]=case_data(('continuity',ARM,s,HORIZON,p,t,False))
        off=pool['JSoff',s]
        ensure(y[0]==off['y'][0] and all(pool[ARM,s]['snapshots'][b]==off['snapshots'][b] for b in (0,1)),
               'reused initial model changed')
        state=read(p/'progress.json')
        costs.append(dict(seed=s,mode='reuse_JSoff',new_offline_updates=0,training_steps=HORIZON*200,
            online_updates=state['grad_step']-3000,evaluation_steps=int(-sum(y)),
            run_seconds=run_intervals(p,HORIZON),initial_sha256=read(p/'provenance.json')['start_model_sha256'],
            curve_sha256=state['curve_sha256'],model_sha256=state['model_sha256']))
    items=defaultdict(list)
    for arm in ARMS:
        summary,grid=summarize('initial',arm,SEEDS,pool)
        items['groups'].append(summary)
        items['snapshots'].extend(grid)
        for s in SEEDS:
            obj=pool[arm,s]
            for b,r in enumerate(obj['y'],1):
                curves.append(dict(arm=arm,seed=s,block=b,reward=r))
            items['by_seed'].append(dict(arm=arm,seed=s,**obj['nums'],fixed10=obj['snapshots'][10]['fixed']))
    for a,b in [(ARM,'JSoff'),(ARM,'JSon'),('JSoff','A'),('JSon','A')]:
        effect,pairs=compare('initial','scoring',a,b,SEEDS,pool)
        items['effects'].append(effect)
        items['pairs'].extend(pairs)
    items.update(costs=costs,online=curves)
    hashes={}
    for key,rows in items.items():
        p=DIR/f'{key}.csv'
        table=pd.DataFrame(rows)
        if not opts.verify:
            atomic_csv(p,table)
        pd.testing.assert_frame_equal(pd.read_csv(p,float_precision='round_trip'),table,check_dtype=False)
        hashes[key]=digest(p)
    meta=dict(script=digest(Path(__file__)),files=hashes,registered_runs_reused=15,
         extra_runs=5,extra_training_steps=sum(v['training_steps'] for v in costs),
         extra_updates=sum(v['online_updates'] for v in costs),inputs={f'{a}_{s}':v['source'] for (a,s),v in pool.items()})
    if not opts.verify:
        save(DIR/'audit.json',meta)
    ensure(read(DIR/'audit.json')==meta,'manifest mismatch')
    print(pd.DataFrame(items['groups'])[['arm','avg','early','n170','fixed0','fixed10','fixedend']].round(3).to_string(index=False))


if __name__=='__main__':
    main()
