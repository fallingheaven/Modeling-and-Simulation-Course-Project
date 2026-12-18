"""7B local controls: change only zero velocity or only the decision decoder.

All actions use a frozen prompt. No external inference, network, or secret required.
"""
import argparse
import time
import hashlib
from pathlib import Path

import numpy as np
import torch
from collect_prompt_pair import get_model, get_tokenizer, verify_weights, protocol, decode
from improvement_data import WORK,OUT,REFPROT
from prompt_pair import (WIDTH,SEED,HORIZON,ROOT,DATA,CACHE,ensure,digest,original_starts,
                         prompt,reset,parse,pack,validate,save_arrays,table,rows,read,save)

ZTEXT='The car is positioned at {x:.3f}, and is stationary with a velocity of 0.000.\nThink step by step.'


def message(arm,obs):
    m=prompt('A',obs)
    if arm=='Z' and float(obs[1])==0:
        m[1]['content']=ZTEXT.format(x=obs[0])
    return m


def make_input(tok,arm,obs):
    enc=[tok.apply_chat_template(message(arm,o),tokenize=False,add_generation_prompt=True) for o in obs]
    return tok(enc,return_tensors='pt',padding=True,add_special_tokens=True)


def select_ids(tok):
    ids=[tok.encode(str(j),add_special_tokens=False) for j in (1,2,3)]
    ensure(all(len(x)==1 for x in ids) and len({x[0] for x in ids})==3,'expected single digit tokens')
    return [x[0] for x in ids]


@torch.inference_mode()
def choice(model,enc,ids):
    src=enc.to('cuda:0')
    torch.cuda.synchronize()
    start=time.monotonic()
    # Decode no text. Condition on the three tokens, without softmax over unrelated completions.
    logits=model(**src,use_cache=False,logits_to_keep=1).logits[:,-1,:].float()
    q=logits[:,ids]
    prob=torch.softmax(q,1)
    mass=torch.exp(torch.logsumexp(q,1)-torch.logsumexp(logits,1))
    out=np.column_stack([prob.cpu().numpy(),mass.cpu().numpy()])
    return out,time.monotonic()-start


def decoded(tok,ids,answers):
    full=tok.batch_decode(np.concatenate([ids,answers],1),skip_special_tokens=True,
                          clean_up_tokenization_spaces=False)
    generated=tok.batch_decode(answers,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    for seq,text,ans in zip(answers,full,generated):
        action,fallback,bad,no_digit=parse(text,ans)
        eos=np.flatnonzero((seq==151645)|(seq==151643))
        n=int(eos[0]+1) if len(eos) else len(seq)
        yield dict(action=int(action),fallback=int(fallback),invalid_last_digit=int(bad),no_digit=int(no_digit),
                   hit_cap=int(not len(eos)),generated_tokens=n,
                   output_sha256=hashlib.sha256(seq[:n].tobytes()).hexdigest())


def score_choice(out):
    ensure(out.ndim==2 and out.shape[1]==4 and np.isfinite(out).all(),'probabilities')
    np.testing.assert_allclose(out[:,:3].sum(axis=1),1,atol=1e-6)
    ensure(np.all(out>=0) and np.all(out<=1.000001),'invalid softmax')
    for prob in out:
        yield dict(action=int(prob[:3].argmax()),left=float(prob[0]),coast=float(prob[1]),
                   right=float(prob[2]),digit_mass=float(prob[3]))


def call(tok,model,arm,g,i,eps,states,signature,old,verify):
    enc=make_input(tok,arm,states)
    ids=enc['input_ids'].numpy().astype(np.int32)
    length=enc['attention_mask'].sum(1).numpy()
    seed=SEED+g*HORIZON+i-1
    f=WORK/'calls'/f'{arm}{g}'/f'{i:03}.npz'
    prior=CACHE/'calls'/f'A{g}'/f'{i:03}.npz'
    reuse=False
    if arm=='Z' and prior.exists():
        ensure(old[i-1]['sha256']==digest(prior),'A cache hash')
        with np.load(prior,allow_pickle=False) as src:
            reuse=(np.array_equal(src['ids'],ids) and np.array_equal(src['episodes'],eps)
                   and src['seed'].item()==seed and src['protocol'].item()==REFPROT)
        if reuse:
            f=prior
    if f.exists():
        with np.load(f,allow_pickle=False) as src:
            np.testing.assert_array_equal(src['ids'],ids)
            np.testing.assert_array_equal(src['episodes'],eps)
            ensure(src['seed'].item()==seed and src['protocol'].item()==(REFPROT if reuse else signature),
                   'cached decoding protocol changed')
            out=src['answers']
            elapsed=0. if reuse else float(src['seconds'])
    else:
        ensure(not verify,'missing call '+str(f))
        if not model:
            model.append(get_model(tok))
        if arm=='Z':
            out,elapsed=decode(model[0],enc,seed)
        else:
            out,elapsed=choice(model[0],enc,select_ids(tok))
        save_arrays(f,ids=ids,episodes=eps,seed=seed,protocol=signature,answers=out,seconds=elapsed)
    ensure(len(out)==len(eps),'size mismatch')
    ans=list(decoded(tok,ids,out) if arm=='Z' else score_choice(out))
    for row,n in zip(ans,length):
        row.update(prompt_tokens=int(n),seed=seed if arm=='Z' else '')
    return ans,dict(step=i,count=len(eps),seconds=elapsed,reused=int(reuse),sha256=digest(f))


def finish(arm,g,rec,calls,sig,verify):
    folder=OUT/'collection'/arm
    name=f'{arm}{g}'
    records=sorted(rec,key=lambda r:(r['episode'],r['step']))
    arrays=pack(records)
    p=folder/(name+'.npz')
    lengths=validate(arrays,range(g*10+1,g*10+11))
    timing=folder/(name+'_calls.csv')
    steps=folder/(name+'_steps.csv')
    if verify:
        with np.load(p,allow_pickle=False) as f:
            for k,x in arrays.items():
                np.testing.assert_array_equal(x,f[k])
        for path,records0 in ((steps,records),(timing,calls)):
            ensure(rows(path)==[{k:str(v) for k,v in r.items()} for r in records0],'raw vs saved '+str(path))
    else:
        save_arrays(p,**arrays)
        table(steps,records)
        table(timing,calls)
    meta=dict(arm=arm,group=g,protocol=sig,lengths=lengths,successes=int(arrays['terminated'].sum()),
              actions=np.bincount(arrays['actions'],minlength=3).tolist(),data_sha256=digest(p),
              steps_sha256=digest(steps),calls_sha256=digest(timing),reused=sum(x['reused'] for x in calls),
              seconds=sum(x['seconds'] for x in calls))
    if verify:
        ensure(meta==read(p.with_suffix('.json')),'meta')
    else:
        save(p.with_suffix('.json'),meta)
    print(name,'verified' if verify else 'ready',meta,flush=True)


def collect(tok,model,arm,g,verify,limit):
    folder=OUT/'collection'/arm
    sig=digest(folder/'protocol.json')
    p=folder/f'{arm}{g}.json'
    if p.exists() and not verify:
        from improvement_data import group
        group(arm,g)
        print('REUSE',p,flush=True)
        return True
    calls0=DATA/f'A{g}_calls.csv'
    ensure(digest(calls0)==read(DATA/f'A{g}.json')['calls_sha256'],'source calls')
    old=rows(calls0)
    states,envs={},{}
    starts=original_starts()
    records,calls=[],[]
    try:
        for e in range(10*g+1,10*g+11):
            envs[e],states[e]=reset(e)
            np.testing.assert_array_equal(states[e],starts[e-1])
        for i in range(1,201):
            if i>limit:
                return False
            eps=list(states)
            results,timing=call(tok,model,arm,g,i,eps,list(states.values()),sig,old,verify)
            calls.append(timing)
            for e,ans in zip(eps,results):
                s=states[e]
                ns,r,done,trunc,_=envs[e].step(ans['action'])
                records.append(dict(arm=arm,episode=e,step=i,x=float(s[0]),v=float(s[1]),
                      x_next=float(ns[0]),v_next=float(ns[1]),reward=float(r),
                      terminated=int(done),truncated=int(trunc),**ans))
                if done or trunc:
                    del states[e]
                else:
                    states[e]=ns
            if not verify and (i==1 or i%10==0):
                progress=dict(arm=arm,group=g,step=i,actions=np.bincount([r['action'] for r in records],
                     minlength=3).tolist(),reused=sum(x['reused'] for x in calls),
                     seconds=round(sum(x['seconds'] for x in calls),1))
                save(WORK/f'progress_{arm}.json',progress)
                print(progress,flush=True)
            if not states:
                break
        ensure(not states,'unfinished collection')
        finish(arm,g,records,calls,sig,verify)
        return True
    finally:
        for env in envs.values():
            env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('arms',nargs='+',choices=('Z','P'))
    p.add_argument('--through',type=int,choices=(1,2,3),default=3)
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    ensure(digest(DATA/'protocol.json')==REFPROT and protocol(verify_weights())==read(DATA/'protocol.json'),
           'A environment or input changed')
    tok=get_tokenizer()
    model=[]
    for arm in a.arms:
        p=OUT/'collection'/arm/'protocol.json'
        m=dict(base=REFPROT,arm=arm,decoder='original' if arm=='Z' else 'greedy_renormalized_first_digit',
               new_zero=ZTEXT if arm=='Z' else None,token_ids=select_ids(tok),runner=digest(Path(__file__)))
        if p.exists() or a.verify:
            ensure(read(p)==m,'changed protocol')
        else:
            save(p,m)
        for g in range(a.through):
            if not collect(tok,model,arm,g,a.verify,a.steps):
                break


if __name__=='__main__':
    main()
