"""Preview TypeSafe Jev Choice by default. Network requires --live AND two explicit limits."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError, URLError

import numpy as np

from improvement_data import OUT, WORK, REFPROT, group
from prompt_pair import (ROOT,BASE,DATA,ensure,digest,read,save,table,save_arrays,reset,pack,validate,
                         original_starts,prompt)

ENDPOINT='https://api.typesafe.ai/v1/systemone'
MODEL='jev-1.14.0'
PRICE=0.042   # dollars / million input tokens, check against TypeSafe before running
MAX_TOKENS=64000
LABELS=('left','coast','right')
OPTIONS=dict(zip(LABELS,('Accelerate left','Do not accelerate','Accelerate right')))
JDIR=OUT/'collection/J'
CACHE=WORK/'jev'
PANEL=BASE/'state_probe/selection.json'


def request_data(s):
    text=prompt('A',s)
    return {'model':MODEL,'state':text[1]['content'].split('\n')[0],
            'questions':{'move':{'type':'choice','instructions':text[0]['content'].split(" Type '1'")[0]
                  +' Select the acceleration for this step.','criteria':OPTIONS}}}


def parse(obj):
    ensure(obj['model']==MODEL,'unexpected model')
    a=obj['answers']['move']
    p=a['probabilities']
    ensure(a['type']=='choice' and set(p)==set(LABELS),'unexpected choices')
    probs=[float(p[k]) for k in LABELS]
    ensure(all(math.isfinite(x) and 0<=x<=1 for x in probs) and abs(sum(probs)-1)<1e-4,'probability vector')
    i=LABELS.index(a['choice'])
    ensure(probs[i]+1e-6>=max(probs),'choice did not maximize probability')
    tokens=obj['usage']['input_tokens']
    ensure(type(tokens) is int and 0<=tokens<=MAX_TOKENS,'unexpected token count')
    return dict(action=i,left=probs[0],coast=probs[1],right=probs[2],input_tokens=tokens)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise RuntimeError('unexpected redirect from TypeSafe')


class Budget:
    def __init__(self,live,max_requests,limit):
        self.live=live
        self.requests=max_requests
        self.limit=limit
        self.used=0
        self.n=0
        if live:
            ensure(os.environ.get('TYPESAFE_API_KEY') and 0<max_requests<=6000 and
                   limit>0 and math.isfinite(limit),'set TYPESAFE_API_KEY and both limits locally')

    def ask(self,key,s):
        payload=request_data(s)
        body=json.dumps(payload,sort_keys=True,ensure_ascii=True).encode('utf-8')
        sha=hashlib.sha256(body).hexdigest()
        p=CACHE/(key+'.json')
        if p.exists():
            cached=read(p)
            ensure(cached['sha256']==sha,'state mismatch')
            return parse(cached['response'])
        ensure(self.live,'missing cached response. No network request made.')
        if self.n>=self.requests or (self.used+MAX_TOKENS)*PRICE/1e6>self.limit:
            raise StopIteration
        req=Request(ENDPOINT,data=body,method='POST',headers={
            'Authorization':'Bearer '+os.environ['TYPESAFE_API_KEY'],'Content-Type':'application/json'})
        self.n+=1
        try:
            with build_opener(NoRedirect()).open(req,timeout=30) as resp:
                response=json.load(resp)
        except HTTPError as exc:
            raise RuntimeError(f'TypeSafe HTTP {exc.code}. Stopped without an automatic retry.') from None
        except URLError:
            raise RuntimeError('TypeSafe unavailable. Stopped without an automatic retry.') from None
        result=parse(response)
        self.used+=result['input_tokens']
        save(p,dict(sha256=sha,response=response))
        return result


def screen(budget):
    rec=[]
    panel=read(PANEL)
    ensure(len(panel)==200 and sum(r['v']<0 for r in panel)==100,'probe panel')
    for i,r in enumerate(panel):
        pred=budget.ask(f'panel/{i:03}',(r['x'],r['v']))
        rec.append(dict(idx=i,x=r['x'],v=r['v'],**pred))
    table(JDIR/'panel.csv',rec)
    print('left push while moving left', sum(r['v']<0 and r['action']==0 for r in rec),'/100')


def collect(budget,through):
    m=JDIR/'protocol.json'
    cfg=dict(model=MODEL,endpoint=ENDPOINT,baseline=REFPROT,example=request_data(original_starts()[0]),
             runner=digest(Path(__file__)),policy='choice',panel_sha256=digest(PANEL))
    ensure(digest(DATA/'protocol.json')==REFPROT,'A prompt changed')
    if m.exists():
        ensure(read(m)==cfg,'changed collection protocol')
    else:
        save(m,cfg)
    for g in range(through):
        meta=JDIR/f'J{g}.json'
        if meta.exists():
            group('J',g)
            continue
        rec=[]
        for e in range(1+10*g,11+10*g):
            env,s=reset(e)
            try:
                for i in range(1,201):
                    ans=budget.ask(f'rollouts/{e:02}/{i:03}',s)
                    y,r,done,trunc,_=env.step(int(ans['action']))
                    rec.append(dict(episode=e,step=i,x=float(s[0]),v=float(s[1]),
                                 x_next=float(y[0]),v_next=float(y[1]),reward=float(r),
                                 terminated=int(done),truncated=int(trunc),**ans))
                    if done or trunc:
                        break
                    s=y
            finally:
                env.close()
        data=pack(rec)
        lengths=validate(data,range(1+10*g,11+10*g))
        save_arrays(meta.with_suffix('.npz'),**data)
        table(JDIR/f'J{g}_steps.csv',rec)
        save(meta,dict(arm='J',group=g,lengths=lengths,protocol=digest(m),
             data_sha256=digest(meta.with_suffix('.npz')),steps_sha256=digest(JDIR/f'J{g}_steps.csv'),
             successes=int(data['terminated'].sum()),actions=np.bincount(data['actions'],minlength=3).tolist(),
             input_tokens=sum(r['input_tokens'] for r in rec)))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--mode',choices=('preview','panel','rollouts'),default='preview')
    cli.add_argument('--through',type=int,choices=(1,2,3),default=1)
    cli.add_argument('--live',action='store_true')
    cli.add_argument('--max-requests',type=int,default=0)
    cli.add_argument('--max-usd',type=float,default=0.)
    a=cli.parse_args()
    if a.mode=='preview':
        print('OFFLINE PREVIEW: no request sent')
        print(json.dumps(request_data((-0.431,-0.015)),indent=2))
        return
    budget=Budget(a.live,a.max_requests,a.max_usd)
    try:
        if a.mode=='panel':
            screen(budget)
        else:
            collect(budget,a.through)
    except StopIteration:
        print('Stopped at request or estimated cost limit. Cached calls will be reused.')
    finally:
        print(f'{budget.n} new requests, {budget.used} confirmed input tokens, estimated USD {budget.used*PRICE/1e6:.6f}')


if __name__=='__main__':
    main()
