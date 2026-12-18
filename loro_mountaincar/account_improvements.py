"""Count actual interactions, updates, elapsed times and the training reused.

Offline time is a subset of time_* intervals. These intervals include setup and
checkpoint writes and can overlap other workers. No speed comparison is implied.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import json

from status_improvements import OUT, ROOT, cases, read
from compare_improvements import export
from verify_improvements import require, sha, csvrows


def untimed_prefix(p):
    # Only an archived interruption with a byte-matched provenance and curve prefix
    # can explain missing elapsed-time records. Never impute a duration.
    info=read(p/'progress.json')
    key=f"{info['arm']}_{info['seed']}"
    archives=list((OUT/'interruptions').glob(key+'_b*'))
    if not archives:
        return 0
    require(len(archives)==1, 'multiple interruptions, audit separately')
    previous=archives[0]
    refs=read(previous/'source.json')
    require(all(sha(previous/k)==v for k,v in refs.items()),'interruption files changed')
    old=read(previous/'progress.json')
    count=old['completed']
    require(old['status']=='running' and old['grad_step']==0 and count==1
            and old['arm']==info['arm'] and old['seed']==info['seed'],'unexpected interruption')
    require(sha(p/'provenance.json')==refs['provenance.json'] and
            csvrows(previous/'curve.csv')==csvrows(p/'curve.csv')[:count],'restart prefix changed')
    require(sha(p/'models/b0.d3')==sha(p/'models/b1.d3')==
            read(previous/'provenance.json')['start_model_sha256'],'restart weights changed')
    return count


def run_intervals(p, n):
    events = {}
    for sub in p.glob('time_*_*.json'):
        raw = read(sub)
        start,stop = int(raw.get('start',raw.get('first'))),int(raw['stop'])
        secs = float(raw.get('seconds',raw.get('elapsed')))
        require(stop >= start and secs >= 0 and stop <= n, f'invalid timing {sub}')
        if start < stop:
            require(start not in events, f'overlapping intervals {p}')
            events[start] = (stop,secs)
    t=untimed_prefix(p)
    total=0.
    for j in sorted(events):
        require(t==j,f'missing timing data {p} after block {t}')
        t,sec=events[j]
        total+=sec
    require(t==n,f'incomplete timing {p} {t} vs {n}')
    return total


def account(c):
    phase,a,s,n,p,test,old=c
    meta=read(p/'provenance.json')
    status=read(p/'progress.json')
    require(status['completed']==n and status['status']=='complete' and status['seed']==s
            and status['online_seed']==s+10000 and status['curve_sha256']==sha(p/'curve.csv'),'trial identity')
    raw=[float(x['reward']) for x in csvrows(p/'curve.csv') if x['phase']=='online']
    require(len(raw)==n and all(-200<=r<=-1 and r==int(r) for r in raw),'return range')
    updates=status['grad_step']-meta['start_step']
    gap=n*200-updates
    require(256<=gap<=260, f'optimizer counter {p}')
    fp=meta['fingerprint']
    time_off=None
    teacher_hash=fp.get('initial_sha256')
    if old:
        mode='existing_run'
    elif a=='Raw':
        mode='untrained'
    elif a.startswith('Head'):
        mode='reuse_encoder'
    elif a in ('T','JSon'):
        mode='reuse_full_offline'
    else:
        mode='new_offline'
        off=p.parent/'offline'
        info=read(off/'provenance.json')
        time_off=float(info.get('seconds',info.get('elapsed')))
        require(time_off>0 and teacher_hash==sha(off/'model_3000.d3')==info['models']['3000'],'offline source')
        require(len(info['models'])==3 and meta['start_step']==3000, 'pretraining schedule')
    spent=run_intervals(p,n) if not old else None
    data=dict(phase=phase,arm=a,seed=s,online_seed=s+10000,mode=mode,online_blocks=n,training_steps=n*200,
        gradient_updates=updates,warmup_gap=gap,online_eval_steps=-int(sum(raw)),prefix_points=len(meta['initial_returns']),
        new_offline_updates=3000 if mode=='new_offline' else 0,new_training_steps=0 if old else n*200,
        new_online_updates=0 if old else updates,run_seconds=spent,untimed_initial_blocks=untimed_prefix(p) if not old else None,offline_seconds_in_run=time_off,
        folder=p.relative_to(ROOT).as_posix(),curve_sha256=status['curve_sha256'],final_sha256=status['model_sha256'],
        source_sha256=teacher_hash,initial_sha256=meta['start_model_sha256'])
    return data


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--partial',action='store_true')
    args=cli.parse_args()
    all_rows=list(cases())
    done=[];index={}
    for case in all_rows:
        f=case[4]/'progress.json'
        if args.partial and (not f.is_file() or read(f)['status']!='complete'):
            continue
        r=account(case)
        done.append(r)
        index[r['arm'],r['seed']]=r
    require(len(index)==len(done),'two writers for one job')
    for r in done:
        if r['mode'] in ('reuse_full_offline','reuse_encoder'):
            source='A' if r['mode']=='reuse_full_offline' else r['arm'][4:]
            parent=index[source,r['seed']]
            require(r['source_sha256'] and r['source_sha256']==parent['source_sha256'],'wrong parent')
    groups=defaultdict(list)
    for r in done:
        groups[r['phase'],r['arm']].append(r)
    def count(runs):
        fields=('online_blocks','training_steps','gradient_updates','online_eval_steps','new_offline_updates',
                'new_training_steps','new_online_updates')
        return dict(runs=len(runs),old_runs=sum(r['mode']=='existing_run' for r in runs),
            new_offline_runs=sum(r['mode']=='new_offline' for r in runs),
            **{k:sum(r[k] for r in runs) for k in fields},
            run_seconds=sum(r['run_seconds'] or 0 for r in runs),
            untimed_initial_blocks=sum(r['untimed_initial_blocks'] or 0 for r in runs),
            offline_seconds_in_run=sum(r['offline_seconds_in_run'] or 0 for r in runs))
    grouped=[dict(phase=phase,arm=arm,**count(runs)) for (phase,arm),runs in groups.items()]
    dst=OUT/'costs'
    dst.mkdir(exist_ok=True)
    export(dst/'by_run.csv',done)
    export(dst/'by_arm.csv',grouped)
    stats=count(done)
    if not args.partial and len(all_rows)==235:
        require(stats['old_runs']==17 and stats['new_offline_runs']==173,'reuse totals')
        require(stats['online_blocks']==66450 and stats['new_training_steps']==12308000,'interaction totals')
    meta=dict(complete=len(done)==len(all_rows),expected=len(all_rows),summary=stats,
              script=sha(Path(__file__)),hashes={name:sha(dst/name) for name in ['by_run.csv','by_arm.csv']})
    tmp=dst/'summary.tmp'
    tmp.write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    tmp.replace(dst/'summary.json')
    print(stats)


if __name__=='__main__':
    main()
