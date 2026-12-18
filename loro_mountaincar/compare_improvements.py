"""Join both experiment registries with no training or GPU imports.

All effects pair equal seeds and the same number of online interactions.
The 10-vs-30 comparison uses 270 blocks from both, never the two unequal ends.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

from status_improvements import OUT, SEEDS, EXTRA, cases, read
from verify_improvements import check_case, csvrows, sha, require, measure

DEST = OUT / 'comparison'
# Left minus right. Contrasts do not redefine any primary metric.
PAIRS = {
    'local': 'B-A C14-A F-A S-A T-A Z-A P-A D-A BC-A BC-D',
    'local_labels': 'D-Dperm BC-BCperm Dperm-A BCperm-A',
    'public_score': 'JSdemo-A JSdemo-JSeq JSeq-A JSoff-A JSon-A JSD-JSdemo JSBC-JSdemo JSBC-JSD',
    'local_transfer': 'HeadA-Raw HeadD-HeadA HeadBC-HeadA HeadD-Raw HeadBC-Raw',
    'archive': 'RD-R RBC-R RBC-RD',
    'archive_labels': 'RD-Rperm RBC-RBCperm Rperm-R RBCperm-R',
    'matched_7b': 'M7D-M7 M7BC-M7 M7BC-M7D',
    'matched_teachers': 'R-M7 RD-M7D RBC-M7BC',
    'alignment': 'Rstd-R RDstd-RD RBCstd-RBC RDstd-Rstd RBCstd-Rstd',
    'fewer_episodes': 'R10D-R10 R10BC-R10 R10BC-R10D',
    'same_horizon': 'R10-R R10D-RD R10BC-RBC',
    'archive_transfer': 'HeadRD-HeadR HeadRBC-HeadR HeadRBC-HeadRD',
}


def rolling(seq):
    return [(sum(seq[i-10:i])/10) for i in range(10, len(seq)+1)]


def case_data(entry):
    phase, arm, seed, n, path, test, old = entry
    anchor, nums, seq, ok = check_case(phase, arm, seed, n, path, test, False)
    require(ok, 'missing test')
    meta = read(test / 'summary.json')
    fixed = defaultdict(list)
    labels = defaultdict(dict)
    for row in csvrows(test/'fixed.csv'):
        fixed[int(row['block'])].append(row)
    for row in csvrows(test/'actions.csv'):
        labels[int(row['block'])][row['split']] = row
    require(set(labels) == set(fixed), 'test mismatch')
    snapshots = {}
    for b, data in sorted(fixed.items()):
        use = labels[b].get('held_out', labels[b].get('training_only'))
        require(use is not None, 'missing label data')
        scheduled = int(data[0]['scheduled'])
        if b not in (0, 1, 2, 3, 5, 10, 20, 50, 100, 150, 200, 250, 270, 290):
            continue
        field = lambda k: float(use[k]) if use[k] else None
        snapshots[b] = dict(fixed=sum(r['success']=='True' for r in data),
            mean_return=mean(float(r['reward']) for r in data), split=use['split'],
            states=int(use['states']), agreement=field('agreement'), always_right=field('always_right'),
            left_recall=field('left_recall'), right_recall=field('right_recall'),
            balanced_lr=field('balanced_lr'), scheduled=scheduled)
    require(snapshots[0]['fixed']==nums['fixed0'] and snapshots[n]['fixed']==nums['fixedend'], 'fixed count')
    return dict(anchor=anchor, old=old, more=bool(meta.get('extended_marks')), y=seq, snapshots=snapshots, nums=nums,
                changed=meta.get('changed'), source=sha(test/'summary.json'))


def average(values):
    return mean(values) if values and None not in values else None


def summarize(cohort, arm, ids, pool):
    rows = [pool[arm,s] for s in ids]
    cases0 = [r['nums'] for r in rows]
    n = len(rows[0]['y'])
    require(all(len(r['y'])==n for r in rows), 'different exposure in one arm')
    timed = lambda k: [r[k] for r in cases0 if r[k] is not None]
    first, hit = timed('first'), timed('rolling170')
    data = dict(cohort=cohort,arm=arm,n=len(ids),blocks=n,avg=mean(timed('avg')),
        sd=stdev(timed('avg')),median=median(timed('avg')),min_avg=min(timed('avg')),max_avg=max(timed('avg')),
        early=sum(timed('early')),evals=len(ids)*n,ever=len(first),
        first_min=min(first,default=None),first_median=median(first) if first else None,
        first_max=max(first,default=None),n170=len(hit),hit_min=min(hit,default=None),
        hit_median=median(hit) if hit else None,hit_max=max(hit,default=None),
        first10=mean(mean(r['y'][:10]) for r in rows),first50=mean(mean(r['y'][:50]) for r in rows),
        last50=mean(timed('last50')),last10=mean(timed('last10')),end170=sum(v>=-170 for v in timed('last10')),
        proportion_windows170=mean(sum(v>=-170 for v in rolling(r['y']))/(n-9) for r in rows),
        fixed0=sum(timed('fixed0')),fixed10=sum(r['snapshots'][10]['fixed'] for r in rows),
        fixedend=sum(timed('fixedend')),tests=64*len(ids),end_seeds=sum(v>0 for v in timed('fixedend')),
        changed=average([r['changed'] for r in rows]))
    fixed_rows = []
    # A first-success snapshot from just one seed must never enter the common grid.
    for b in sorted(set.intersection(*(set(r['snapshots']) for r in rows))):
        vals = [r['snapshots'][b] for r in rows]
        if not all(v['scheduled'] for v in vals) and not (b in (2,3,5,20,150,250) and all(r['more'] for r in rows)):
            continue
        require(len({(v['split'], v['states']) for v in vals})==1, 'mixed reference set')
        fixed_rows.append(dict(cohort=cohort,arm=arm,block=b,n=len(rows),
            reached=sum(v['fixed'] for v in vals),tests=64*len(ids),split=vals[0]['split'],
            states=vals[0]['states'],**{k:average([v[k] for v in vals]) for k in
            ('mean_return','agreement','always_right','left_recall','right_recall','balanced_lr')}))
    return data, fixed_rows


def compare(cohort, family, arm, ref, ids, pool):
    results = []
    info = dict(cohort=cohort, family=family, arm=arm, reference=ref)
    for s in ids:
        trial, base = pool[arm,s], pool[ref,s]
        require(trial['anchor']==base['anchor'], 'unpaired starts')
        horizon = min(len(trial['y']),len(base['y']))
        require(family=='same_horizon' or len(trial['y'])==len(base['y']), 'different horizons')
        x, y = trial['y'][:horizon], base['y'][:horizon]
        tied = [a-b for a,b in zip(x,y)]
        a, b = measure(x), measure(y)
        fx, fy = trial['snapshots'], base['snapshots']
        require(horizon in fx and horizon in fy, 'no common endpoint')
        results.append(dict(**info,seed=s,blocks=horizon,delta=mean(tied),delta10=mean(tied[:10]),
            delta50=mean(tied[:50]),delta_last50=mean(tied[-50:]),delta_early=a['early']-b['early'],
            delta_fixed0=fx[0]['fixed']-fy[0]['fixed'],delta_fixed10=fx[10]['fixed']-fy[10]['fixed'],
            delta_fixedend=fx[horizon]['fixed']-fy[horizon]['fixed']))
    values = [r['delta'] for r in results]
    leave_out = [mean(values[:i]+values[i+1:]) for i in range(len(values))]
    summary = dict(**info,n=len(ids),blocks=results[0]['blocks'],delta=mean(values),median=median(values),
        minimum=min(values),maximum=max(values),loo_min=min(leave_out),loo_max=max(leave_out),
        wins=sum(v>0 for v in values),ties=sum(v==0 for v in values),losses=sum(v<0 for v in values),
        **{k:mean(r[k] for r in results) for k in ('delta10','delta50','delta_last50')},
        **{k:sum(r[k] for r in results) for k in ('delta_early','delta_fixed0','delta_fixed10','delta_fixedend')})
    return summary,results


def export(path, rows):
    require(rows, f'empty table {path}')
    tmp=path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--partial',action='store_true')
    opts=cli.parse_args()
    registry=list(cases())
    pool={}
    for entry in registry:
        phase,a,s,_,_,test,_=entry
        if opts.partial and not (test/'summary.json').is_file():
            continue
        require((a,s) not in pool,'duplicate records')
        pool[a,s]=case_data(entry)
    output=defaultdict(list)
    for cohort,ids in [('initial',list(SEEDS)),('confirm',list(EXTRA)),('combined',list(SEEDS)+list(EXTRA))]:
        eligible = [a for a in dict.fromkeys(e[1] for e in registry) if all((a,s) in pool for s in ids)]
        for a in eligible:
            data, marks=summarize(cohort,a,ids,pool)
            output['groups'].append(data)
            output['snapshots'].extend(marks)
        for family,contrast in PAIRS.items():
            for pair in contrast.split():
                a,ref=pair.split('-')
                if a not in eligible or ref not in eligible:
                    continue
                rec,rows=compare(cohort,family,a,ref,ids,pool)
                output['effects'].append(rec)
                if cohort!='combined':
                    output['pairs'].extend(rows)
    if not opts.partial:
        require(len(output['effects'])==sum(len(v.split()) for v in PAIRS.values())+2*(7+3),
                'missing planned contrasts')
    DEST.mkdir(parents=True,exist_ok=True)
    hashes={}
    for name,rows in output.items():
        p=DEST/(name+'.csv')
        export(p,rows)
        hashes[name]=sha(p)
    meta=dict(complete=len(pool)==len(registry),expected=len(registry),cases=len(pool),
              reused=sum(v['old'] for v in pool.values()),files=hashes,code=sha(Path(__file__)),
              inputs={f'{a}_{s}':v['source'] for (a,s),v in pool.items()})
    path=DEST/'audit.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    tmp.replace(path)
    print(len(pool),'tested cases',len(output['groups']),'complete groups with pooled summaries',
          len(output['effects']),'contrasts')


if __name__=='__main__':
    main()
