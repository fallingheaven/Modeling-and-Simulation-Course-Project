"""Independent, standard-library numerical audit. Never loads a model or starts training."""
import argparse
import csv
import hashlib
from collections import Counter,defaultdict
import json
from math import isclose
from pathlib import Path
from statistics import mean

from status_improvements import ROOT, OUT, SEEDS, EXTRA, cases, read

def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(p):
    s=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):
            s.update(buf)
    return s.hexdigest()


def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def pattern(rows):
    return ([int(row['point']) for row in rows],[row['phase'] for row in rows])


def good_equal(a,b):
    if a is None:
        return b is None or b==''
    return b is not None and b!='' and isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-9)


def check_record(rec,checks,p):
    for k,v in checks.items():
        require(good_equal(v,rec[k]),f'{p} {k}: expected {v}, found {rec[k]}')


def measure(seq):
    moving=[sum(seq[i-9:i+1])/10 for i in range(9,len(seq))]
    return dict(avg=mean(seq),first=next((i for i,v in enumerate(seq,1) if v>-200),None),
               rolling170=next((i for i,v in enumerate(moving,10) if v>=-170),None),
               early=sum(v>-200 for v in seq),early_last50=sum(v>-200 for v in seq[-50:]),
               last50=mean(seq[-50:]),last10=mean(seq[-10:]),max10=max(moving))


def check_case(phase,arm,s,n,path,test,deep):
    flag=read(path/'progress.json')
    prov=read(path/'provenance.json')
    require(flag['status']=='complete' and flag['completed']==n==flag['online_blocks'] and
            flag['seed']==s and flag['online_seed']==s+10000 and flag['target_update_interval']==
            (1000 if arm=='T' else 200),'flag '+str(path))
    require(prov['buffer_count']==0 and prov['start_step']==(0 if arm.startswith('Head') or arm=='Raw' else 3000),
            'not fresh '+str(path))
    require(prov['config']['seed']==s and prov['config']['target_update_interval']==flag['target_update_interval'],
            'metadata')
    for file,key in [('curve.csv','curve'),('checkpoint.pkl','checkpoint'),(f'models/b{n}.d3','model')]:
        if key=='curve' or deep:
            require(sha(path/file)==flag[key+'_sha256'],'changed file '+str(path/file))
    raw=csvrows(path/'curve.csv')
    prefix=0 if arm.startswith('Head') or arm=='Raw' else 300-n
    require(pattern(raw)==(list(range(1,n+prefix+1)),['prefix']*prefix+['online']*n),'prefix order')
    require([float(x['reward']) for x in raw[:prefix]]==prov['initial_returns'],'bad prefix')
    y=[float(r['reward']) for r in raw[prefix:]]
    require(all(v==int(v) and -200<=v<=-1 for v in y) and sum(y)+sum(prov['initial_returns'])==flag['score'],
            'wrong native return')
    require(flag['first_online']==y[0],'first score')
    numbers=measure(y)
    anchor=(prov['start_rng'],prov['ready_rng'])
    if not (test/'summary.json').exists():
        return anchor,numbers,y,False
    meta=read(test/'summary.json')
    require((meta['arm'],meta['seed'],meta['blocks'],meta['source'])==(arm,s,n,flag['curve_sha256']),
            'wrong trial')
    for name,digest in meta['files'].items():
        require(sha(test/f'{name}.csv')==digest,'changed tests '+str(test))
    states=csvrows(test/'fixed.csv')
    fixed=defaultdict(dict)
    for x in states:
        i=int(x['block']); b=int(x['eval_seed'])
        require(b not in fixed[i] and x['arm']==arm and int(x['seed'])==s,'wrong trial id')
        r=float(x['reward'])
        require(-200<=r<=-1 and -r==sum(int(x[z]) for z in ('left','coast','right')),'actions vs score')
        require(x['success'] in ('True','False') and (x['success']=='True' or r==-200),'termination')
        fixed[i][b]=int(x['success']=='True')
    require(set((0,1,10,50,100,200,n)).issubset(fixed) and fixed[0]==fixed[1],'scheduled snapshots or b0/b1')
    require(all(set(v)==set(range(100000,100064)) for v in fixed.values()),'different starts')
    require(set(fixed)=={int(m['block']) for m in csvrows(test/'models.csv')},'missing models')
    if deep:
        for m in csvrows(test/'models.csv'):
            require(sha(ROOT/m['path'])==m['sha256'],'broken model '+m['path'])
    first=numbers['first']
    numbers.update(fixed0=sum(fixed[0].values()),fixedend=sum(fixed[n].values()),
                   fixedfirst=sum(fixed[first].values()) if first in fixed else None)
    check_record(meta,numbers,test)
    for rec in csvrows(test/'actions.csv'):
        matrix=[[int(rec[f'true{i}_pred{j}']) for j in range(3)] for i in range(3)]
        count=sum(map(sum,matrix))
        matches=sum(matrix[i][i] for i in range(3))
        checks=dict(states=count,matches=matches,agreement=matches/count,always_right=sum(matrix[2])/count)
        for label,k in [('left_recall',0),('right_recall',2)]:
            checks[label]=matrix[k][k]/sum(matrix[k]) if sum(matrix[k]) else None
        check_record(rec,checks,test)
    return anchor,numbers,y,True


def checksums(folder,record):
    meta=read(folder/record)
    for k,v in meta['files'].items():
        require(sha(folder/f'{k}.csv')==v,'summary hash '+str(folder/k))


def datasets():
    cache=OUT/'jev_score/mountaincar.json'
    require(sha(cache)=='fb7f04fe22b83aa47c7bff34cdebc9be979ad98a84dbc7b1185a42362251fac1','public cache')
    scores=read(cache)
    keys=set()
    trends=['large decrease','small decrease','unchanged','small increase','large increase']
    for key,value in scores['entries'].items():
        state=json.loads(key)
        level=5 if state['goal_reached'] else trends.index(state['change'])
        label=scores['reward_values'][level]
        require(value['verdict']['reward']==label,'rule equivalence')
        keys.add((state['height_band'],state['change'],state['goal_reached']))
    require(len(keys)==50,'cache coverage')
    raw=csvrows(OUT/'jev_score/decisions.csv')
    for row in raw:
        scores=[float(row['score_'+k]) for k in ['left','coast','right']]
        require(int(row['action'])==scores.index(max(scores)),'bad decision')
    require(len(raw)==3701 and sum(int(r['terminated']) for r in raw)==30,'score teacher')


def reports(allrows):
    for archive,folder,manifest in [(False,OUT/'analysis','manifest.json'),(True,OUT/'archive32/analysis','audit.json')]:
        checksums(folder,manifest)
        meta=read(folder/manifest)
        require(meta['deep'] and (not meta['missing'] if archive else meta['complete']),'incomplete summary')
        want={(arm,s):v for (phase,arm,s),v in allrows.items() if (phase=='archive32')==archive}
        records=csvrows(folder/'by_seed.csv')
        require(len(want)==len(records) and set(want)=={(r['arm'],int(r['seed'])) for r in records},'trial registry')
        grouped=defaultdict(list)
        sequences=defaultdict(list)
        for row in csvrows(folder/'online.csv'):
            key=(row['arm'],int(row['seed']))
            require(len(sequences[key])+1==int(row['block']),'online ordering')
            sequences[key].append(float(row['reward']))
        for rec in records:
            key=rec['arm'],int(rec['seed'])
            nums,y=want[key]
            require(sequences[key]==y,'curve mismatch')
            check_record(rec,nums,str(key))
            grouped[rec['arm'],rec.get('cohort')].append(nums)
        for rec in csvrows(folder/'by_arm.csv'):
            vals=grouped.pop((rec['arm'],rec.get('cohort')))
            require(len(vals)==5,'wrong seed count')
            check_record(rec,dict(n=5,early=sum(v['early'] for v in vals),
                           avg=mean(v['avg'] for v in vals),fixed0=sum(v['fixed0'] for v in vals),
                           fixedend=sum(v['fixedend'] for v in vals),
                           n170=sum(v['rolling170'] is not None for v in vals)),rec['arm'])
        require(not grouped,'missing aggregate')
    for pair in csvrows(OUT/'analysis/pairs.csv'):
        c=pair['cohort']; s=int(pair['seed'])
        real={a:nums for (p,a,k),(nums,y) in allrows.items() if p!='archive32' and k==s and
              (c=='confirm')==(p=='confirm')}
        a,b=real[pair['arm']],real[pair['ref']]
        check_record(pair,dict(delta=a['avg']-b['avg'],delta_early=a['early']-b['early'],
                     delta_fixedend=a['fixedend']-b['fixedend']),'paired deltas')


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--partial',action='store_true')
    arg.add_argument('--deep',action='store_true')
    opt=arg.parse_args()
    datasets()
    info={}; anchors={}; missing=[]; reused=0; tested=0
    registered=list(cases())
    require(len(registered)==len({r[4] for r in registered}), 'duplicate paths')
    for phase,arm,s,n,folder,test,old in registered:
        status=folder/'progress.json'
        if not status.is_file() or read(status)['status']!='complete':
            missing.append((phase,arm,s))
            continue
        anchor,nums,y,ok=check_case(phase,arm,s,n,folder,test,opt.deep)
        require(anchor==anchors.setdefault(s,anchor),'unpaired random stream '+str(folder))
        info[phase,arm,s]=(nums,y)
        tested+=int(ok)
        reused+=int(old)
    print('verified native curves',len(info),'reused',reused,'verified fixed tests',tested,
          'unique seeds',len(anchors),'missing',len(missing),flush=True)
    if not opt.partial:
        require(len(info)==tested==len(registered),'outstanding records '+str(missing[:10]))
        reports(info)
        print('All training, evaluation and aggregate records agree.')


if __name__=='__main__':
    main()
