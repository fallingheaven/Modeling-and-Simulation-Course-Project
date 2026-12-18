"""Re-use the public JevRL frozen Score table. Never contacts an external service.

See results/improvements/jev_score/LICENSE.txt for the upstream MIT notice.
"""
from collections import Counter
import itertools
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from improvement_data import OUT, group, data_for
from prompt_pair import (ensure, read, digest, save, table, save_arrays, pack, reset, validate,
                         original_starts,corpus)

FOLDER=OUT/'jev_score'
TABLE=FOLDER/'mountaincar.json'
COMMIT='5b1e313d10b9a0cea6c4e41c1cfbd67db5248b80'
CACHE_SHA='fb7f04fe22b83aa47c7bff34cdebc9be979ad98a84dbc7b1185a42362251fac1'
BANDS=('very low','low','medium','high','very high')
MOVES=('large decrease','small decrease','unchanged','small increase','large increase')
RULE=(-.06,-.03,-.01,.02,.05,1.)


def read_score():
    ensure(digest(TABLE)==CACHE_SHA and digest(FOLDER/'LICENSE.txt')==
           'cae16b2a6beb6409d0307720d65545be1775a0f71fd80708cb47c53cd7885435','score table/license')
    src=read(TABLE)
    ensure(src['provider']=='jev' and src['task']=='mountaincar' and
           src['abstraction']=='classic-transition-rubrics-v1' and src['question']['type']=='score'
           and tuple(src['reward_values'])==RULE,'wrong cache')
    result={}
    for key,obj in src['entries'].items():
        c,v=obj['context'],obj['verdict']
        ensure(json.loads(key)==c and c['game']=='mountaincar' and v['provider']=='jev' and
              v['upstream_provider']=='TypeSafe' and v['model']=='typesafe/jev-1.13-20260917','provider')
        code=(c['goal_reached'],MOVES.index(c['change']),BANDS.index(c['height_band']))
        ensure(code not in result,'duplicate score')
        score=5 if code[0] else code[1]
        ensure(v['reward']==RULE[score] and np.isfinite(v['reward']),'Jev and human rules disagree')
        result[code]=float(v['reward'])
    ensure(set(result)==set(itertools.product((False,True),range(5),range(5))),'incomplete cache')
    return result


SCORES=read_score()


def energy(s):
    return 0.5*float(s[1])**2+(0.0025/3)*np.sin(3*float(s[0]))


def context(before,after,goal):
    diff=energy(after)-energy(before)
    amp=abs(diff)
    trend=2 if amp<=1e-7 else 2+(1 if diff>0 else -1)*(1+int(amp>2e-5))
    height=(np.sin(3*float(after[0]))+1)/2
    return bool(goal),trend,max(0,min(4,int(height*5)))


def score(before,after,goal):
    return SCORES[context(before,after,goal)]


def score_array():
    d=group('A',0)
    return np.asarray([score(x,y,t) for x,y,t in zip(d['observations'],d['next_observations'],d['terminated'])],
                      dtype=np.float32)


class ScoreTraining(gym.Wrapper):
    """A view used only inside fit_online. Evaluation gets the same bare environment."""
    def __init__(self,env):
        super().__init__(env)
        self.last=None
        self.count=Counter()
        self.total=0

    def reset(self,**kwargs):
        obs,info=self.env.reset(**kwargs)
        self.last=obs.copy()
        return obs,info

    def step(self,action):
        obs,native,goal,limit,info=self.env.step(action)
        ensure(native==-1 and self.last is not None,'unexpected native reward or reset')
        key=context(self.last,obs,goal)
        self.count[key]+=1
        self.total+=1
        self.last=obs.copy()
        return obs,SCORES[key],goal,limit,info


def trajectory():
    sim=gym.make('MountainCar-v0').unwrapped
    sim.reset(seed=71)
    starts=original_starts()
    try:
        for e in range(1,31):
            env,x=reset(e)
            try:
                np.testing.assert_array_equal(x,starts[e-1])
                for t in range(1,201):
                    options=[]
                    for action in (0,1,2):
                        sim.state=np.array(env.unwrapped.state,copy=True)
                        y,_,term,_,_=sim.step(action)
                        key=context(x,y,term)
                        options.append((SCORES[key],y,term,key))
                    vals=[o[0] for o in options]
                    a=int(np.argmax(vals))
                    y,r,end,limit,_=env.step(a)
                    np.testing.assert_array_equal(y,options[a][1])
                    ensure(end==options[a][2] and r==-1 and
                           a==int(np.argmax([RULE[5 if q[3][0] else q[3][1]] for q in options])),
                           'score/rule/simulator mismatch')
                    yield dict(episode=e,step=t,x=float(x[0]),v=float(x[1]),x_next=float(y[0]),
                               v_next=float(y[1]),reward=float(r),terminated=int(end),truncated=int(limit),
                               action=a,score_left=vals[0],score_coast=vals[1],score_right=vals[2],
                               tied=int(vals.count(max(vals))>1),band=options[a][3][2],trend=options[a][3][1])
                    if end or limit:
                        break
                    x=y
            finally:
                env.close()
    finally:
        sim.close()


def prepare():
    records=list(trajectory())
    table(FOLDER/'decisions.csv',records)
    details=[]
    for i in range(3):
        rows0=[r for r in records if (r['episode']-1)//10==i]
        data=pack(rows0)
        lengths=validate(data,range(i*10+1,i*10+11))
        p=FOLDER/f'teacher{i}.npz'
        if p.is_file():
            with np.load(p,allow_pickle=False) as f:
                for k,v in data.items():
                    np.testing.assert_array_equal(f[k],v)
        else:
            save_arrays(p,**data)
        details.append(dict(batch=i,sha256=digest(p),lengths=lengths,n=len(rows0),
                       solved=int(data['terminated'].sum()),ties=sum(r['tied'] for r in rows0),
                       actions=np.bincount(data['actions'],minlength=3).tolist()))
    q=score_array()
    out=dict(commit=COMMIT,source='https://github.com/Bring-AI/jev-rl/tree/'+COMMIT,
             file='experiments/jevrl-v1/judgments/mountaincar.json',sha256=CACHE_SHA,
             rubric_sha256='f7fba6c8eec3891fe654ff8ea890a7967f68724d417fcf3b3046c53ba5afddee',
             source_code=digest(Path(__file__)),rules_exact=len(SCORES),n_preview=3*len(records),
             native_actions=len(records),groups=details,offline_scores={str(v):int((q==v).sum()) for v in RULE},
             decisions=digest(FOLDER/'decisions.csv'))
    save(FOLDER/'audit.json',out)
    print(details,out['offline_scores'])


def batch(i):
    audit=read(FOLDER/'audit.json')
    p=FOLDER/f'teacher{i}.npz'
    ensure(audit['sha256']==CACHE_SHA and audit['source_code']==digest(Path(__file__))
           and audit['groups'][i]['sha256']==digest(p),'teacher source')
    with np.load(p,allow_pickle=False) as f:
        data={k:v for k,v in f.items()}
    ensure(validate(data,range(i*10+1,i*10+11))==audit['groups'][i]['lengths'],'validation')
    return data


def clipped():
    d=group('A',0)
    lens=corpus(batch(0)).episode_lengths
    ensure(sum(lens)<2000,'equal-length group duplicates A')
    ix=np.concatenate([np.arange(n)+200*j for j,n in enumerate(lens)])
    data={k:v[ix] for k,v in d.items()}
    data['truncated'][np.cumsum(lens)-1]=True
    return corpus(data)


if __name__=='__main__':
    prepare()
