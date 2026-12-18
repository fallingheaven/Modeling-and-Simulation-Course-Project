"""Data partitions and immutable baseline references for MountainCar ablations."""
from pathlib import Path
import numpy as np
from prompt_pair import (ROOT, BASE as AB, DATA as ADATA, SEEDS, load_group, corpus,
                         validate, read, digest, ensure)
from dataset_utils import TransitionCorpus, transition_corpus_sha256

OUT = ROOT / 'results/improvements'
WORK = ROOT / '.runs/improvements'
STEP6 = ROOT / 'results/step6_gpu251'
IMPORTED = ROOT / 'results/teacher14'
ARMS = ('A', 'B', 'C14', 'D', 'BC', 'F', 'S', 'T', 'Z', 'P', 'J',
        'R', 'RD', 'RBC', 'Zeq', 'Peq', 'Jeq')
ARCHIVE = ('R','RD','RBC')
ALGORITHM = {'D':'margin', 'BC':'bc','RD':'margin','RBC':'bc'}
INPUT = {'B':'B', 'C14':'C14','F':'F', 'Z':'Z','J':'J','P':'P',
         'Zeq':'Zeq','Peq':'Peq','Jeq':'Jeq', **{a:'R' for a in ARCHIVE}}
REFPROT = '332e2e6db22ee0c12cd58c497bda99006c09f3f18b1a3e0971d2eb52330effe2'


def horizon(arm):
    return 270 if arm in ARCHIVE else 290


def baseline(arm):
    return 'R' if arm in ARCHIVE else 'A'


def old(arm, seed):
    return arm in ('A','B','C14') or (arm=='R' and seed==SEEDS[0])


def root(arm, seed):
    ensure(arm in ARMS and seed in SEEDS, 'unknown arm or seed')
    return OUT / 'train' / f'{arm}_{seed}'


def dest(arm, seed, total=None):
    total = total or horizon(arm)
    if old(arm,seed) and total == horizon(arm):
        if arm=='R':
            return STEP6/'local/32b_30_3000/r1_main'
        if arm=='C14':
            return IMPORTED/f'train/C_{seed}/b290'
        return AB/f'train/{arm}_{seed}/b290'
    return root(arm,seed)/f'b{total}'


def offline(arm,seed):
    if arm=='T':
        return offline('A',seed)
    if old(arm,seed):
        if arm=='R':
            return STEP6/'pretraining/32b_30'
        return dest(arm,seed).parent/'offline'
    return root(arm,seed)/'offline'


def checked_offline(arm,seed):
    folder=offline(arm,seed)
    meta=read(folder/'provenance.json')
    ensure(meta['seed']==seed,'offline seed')
    rec=meta['models']['3000']
    p=folder/'model_3000.d3'
    ensure(digest(p)==(rec['sha256'] if isinstance(rec,dict) else rec),'offline digest '+str(p))
    return p, meta


def complete(arm,seed,total=None,deep=True):
    total=total or horizon(arm)
    folder=dest(arm,seed,total)
    from prompt_pair import rows
    stat=read(folder/'progress.json')
    ensure(stat['status']=='complete' and stat['completed']==stat['online_blocks']==total and
           stat['seed']==seed and stat['online_seed']==seed+10000 and
           stat['grad_step']==3000+200*total-258 and
           stat['target_update_interval']==(1000 if arm=='T' else 200),'incomplete '+str(folder))
    ensure(stat['arm']=={'C14':'C','R':'32b_30_3000'}.get(arm,arm) if old(arm,seed)
           else stat['arm']==arm,'arm mismatch')
    for name,k in [('curve.csv','curve'),(f'models/b{total}.d3','model'),('checkpoint.pkl','checkpoint')]:
        if deep or k=='curve':
            ensure(digest(folder/name)==stat[k+'_sha256'],'digest '+str(folder/name))
    curve=rows(folder/'curve.csv')
    n=300-horizon(arm)
    ensure([r['phase'] for r in curve]==['prefix']*n+['online']*total and
           sum(float(r['reward']) for r in curve)==stat['score'],'invalid prefix or score')
    scores=[float(r['reward']) for r in curve[n:]]
    ensure(all(-200<=r<=-1 for r in scores),'bad return')
    return scores


def group(source,i):
    if source in ('A','B'):
        ensure(digest(ADATA/'protocol.json')==REFPROT,'baseline changed')
        return load_group(source,i)
    if source=='C14':
        folder,tag=IMPORTED/'collection','C'
    else:
        ensure(source in ('Z','P','J'),'unknown source')
        folder,tag=OUT/'collection'/source,source
    p=folder/f'{tag}{i}.npz'
    meta=read(p.with_suffix('.json'))
    ensure(digest(p)==meta['data_sha256'] and digest(folder/'protocol.json')==meta['protocol'],'teacher hash')
    with np.load(p,allow_pickle=False) as f:
        arrays={k:f[k] for k in f.files}
    lengths=validate(arrays,range(i*10+1,i*10+11))
    ensure(lengths==meta['lengths'],'teacher lengths')
    return arrays


def combine(groups):
    return {k:np.concatenate([d[k] for d in groups]) for k in groups[0]}


def selected():
    pairs=[group('A',j) for j in range(2)]
    picked=[]
    rows=[]
    for i in range(1,11):
        cand=[{k:v[d['episodes']==i+j*10] for k,v in d.items()} for j,d in enumerate(pairs)]
        m=[float(d['next_observations'][:,0].max()) for d in cand]
        win=int(m[1]>m[0])
        picked.append(cand[win])
        rows.append(dict(i=i,left=i,right=i+10,x1=m[0],x2=m[1],selected=i+win*10))
    return combine(picked),rows


def data_for(arm):
    source=INPUT.get(arm,'A')
    if source=='R':
        from audit_step6_cache import load_corpus
        return load_corpus('32b',30)
    if source=='F':
        data,_=selected()
    elif source.endswith('eq'):
        other=corpus(group(source[0],0))
        ensure(other.transition_count<2000,'matched A identical to original')
        orig=group('A',0)
        idx=np.concatenate([np.arange(length)+200*i for i,length in enumerate(other.episode_lengths)])
        data={k:v[idx] for k,v in orig.items()}
        data['truncated'][np.cumsum(other.episode_lengths)-1]=True
    else:
        data=group(source,0)
    return corpus(data)


def code(arm):
    return dict(source=INPUT.get(arm,'A'),objective=ALGORITHM.get(arm,'td'),
                fmt='standard' if arm=='S' else 'author_shift', interval=1000 if arm=='T' else 200)
