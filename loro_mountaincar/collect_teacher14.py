"""Replay-safe local 14B collection. The only system prompt is the frozen A prompt."""
import argparse
import hashlib
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import collect_prompt_pair as original
from prompt_pair import (GENERATION, HORIZON, PROMPTS, ROOT, SEED, WIDTH, digest, ensure,
                         original_starts, pack, parse, prompt, read, reset, rows, save,
                         save_arrays, table, validate)
from teacher14_common import (A_CACHE,A_DATA,A_PROTOCOL,CACHE,DATA,PANEL,REFERENCE,
                             SELECTION,WEIGHTS,series)

PROTOCOL=DATA/"protocol.json"
MANIFEST_SHA="ae7efb5c145a718ff4273b28858adb631696035e0df2d0331bc70e95bdedddf9"
MODEL_ID="Qwen/Qwen2.5-14B-Instruct"


def configuration(check_files=True):
    ensure(digest(A_DATA/"protocol.json")==A_PROTOCOL,"baseline changed")
    base=read(A_DATA/"protocol.json")
    ensure(original.protocol(base["weights"])==base,"runtime diverged from baseline")
    ensure(digest(WEIGHTS/"manifest.json")==MANIFEST_SHA,"model file list changed")
    files={q["Path"]:q for q in read(WEIGHTS/"manifest.json")}
    ensure(len(files)==16 and sum(n.endswith(".safetensors") for n in files)==8,"14B snapshot")
    for key in ("tokenizer.json","tokenizer_config.json","merges.txt","vocab.json"):
        ensure(files[key]["Sha256"]==base["weights"][key]["Sha256"],"different tokenizer")
    for name,info in files.items():
        if check_files or not name.endswith(".safetensors"):
            path=WEIGHTS/name
            ensure(path.stat().st_size==info["Size"] and digest(path)==info["Sha256"],"wrong file: "+name)
    cfg=read(WEIGHTS/"config.json")
    ensure((cfg["hidden_size"],cfg["num_hidden_layers"],cfg["num_key_value_heads"])==(5120,48,8),
           "unexpected 14B architecture")
    generation=read(WEIGHTS/"generation_config.json")
    ensure(generation==read(original.WEIGHTS/"generation_config.json"),"generation defaults")
    ensure(digest(REFERENCE/"selection.json")==SELECTION,"state panel changed")
    info={k:v for k,v in base.items() if k not in ("weights","model","prompts","hint","source")}
    info.update(model=MODEL_ID,weights=files,prompt=PROMPTS["A"],baseline=A_PROTOCOL,selection=SELECTION,
                source={**base["source"],**{n:digest(ROOT/n) for n in
                        ("teacher14_common.py","collect_teacher14.py")}})
    return info


def tokenizer():
    tok=AutoTokenizer.from_pretrained(WEIGHTS,local_files_only=True,trust_remote_code=False,padding_side="left")
    tok.add_special_tokens({"pad_token":"<pad>"})
    ensure(len(tok)==151666,"wrong vocabulary")
    starts=original_starts()
    for g in range(3):
        with np.load(A_CACHE/f"calls/A{g}/001.npz",allow_pickle=False) as ref:
            enc=original.encode(tok,"A",starts[WIDTH*g:WIDTH*(g+1)])
            np.testing.assert_array_equal(enc["input_ids"].numpy(),ref["ids"])
    return tok


def get_model(tok):
    settings=BitsAndBytesConfig(load_in_8bit=True,llm_int8_threshold=6.0)
    torch.cuda.reset_peak_memory_stats()
    t=time.monotonic()
    model=AutoModelForCausalLM.from_pretrained(WEIGHTS,local_files_only=True,trust_remote_code=False,
        use_safetensors=True,quantization_config=settings,device_map={"":0},torch_dtype=torch.float16,
        attn_implementation="sdpa")
    model.resize_token_embeddings(len(tok),mean_resizing=False)
    model.eval()
    ensure(model.is_loaded_in_8bit and str(model.device)=="cuda:0" and
           all(t.device.type=="cuda" for t in model.parameters()),"8-bit CUDA inference required")
    ensure(model.generation_config.repetition_penalty==1.05 and
           model.generation_config.eos_token_id==[151645,151643],"generation defaults")
    torch.cuda.empty_cache()
    setup=dict(device=torch.cuda.get_device_name(0),seconds=time.monotonic()-t,
               model_bytes=model.get_memory_footprint(),peak_allocated=torch.cuda.max_memory_allocated(),
               peak_reserved=torch.cuda.max_memory_reserved(),free_bytes=torch.cuda.mem_get_info()[0],
               layers=model.config.num_hidden_layers)
    save(CACHE/"load.json",setup)
    print("14B loaded",setup,flush=True)
    return model


class Teacher:
    def __init__(self, tok, verify):
        self.tok=tok
        self.verify=verify
        self.model=None
        self.signature=digest(PROTOCOL)

    def query(self, group, step, episodes, states):
        ids=original.encode(self.tok,"A",states)
        tokens=ids["input_ids"].numpy().astype(np.int32)
        lengths=ids["attention_mask"].numpy().sum(axis=1)
        seed=SEED+group*HORIZON+step-1
        path=CACHE/f"calls/C{group}/{step:03}.npz"
        if path.exists():
            with np.load(path,allow_pickle=False) as f:
                np.testing.assert_array_equal(f["ids"],tokens)
                np.testing.assert_array_equal(f["episodes"],episodes)
                ensure(f["protocol"].item()==self.signature and int(f["seed"])==seed,"stale inference cache")
                answers,seconds=f["answers"],float(f["seconds"])
        else:
            ensure(not self.verify,f"missing generation {path}")
            if self.model is None:
                self.model=get_model(self.tok)
            answers,seconds=original.decode(self.model,ids,seed)
            save_arrays(path,ids=tokens,episodes=episodes,protocol=self.signature,
                        seed=seed,answers=answers,seconds=seconds)
        ensure(len(answers)==len(tokens) and 0<answers.shape[1]<=GENERATION["max_new_tokens"],"batch length")
        def decode(x):
            return self.tok.batch_decode(x,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        texts=decode(np.concatenate([tokens,answers],axis=1))
        generated=decode(answers)
        predictions=[]
        for seq,text,completion,n in zip(answers,texts,generated,lengths):
            action,fallback,bad,missing=parse(text,completion)
            eos=np.flatnonzero((seq==151645)|(seq==151643))
            ntok=int(eos[0]+1) if len(eos) else len(seq)
            predictions.append(dict(action=action,seed=seed,fallback=int(fallback),invalid_last_digit=int(bad),
                                    no_digit=int(missing),hit_cap=int(not len(eos)),prompt_tokens=int(n),
                                    generated_tokens=ntok,
                                    output_sha256=hashlib.sha256(seq[:ntok].tobytes()).hexdigest()))
        return predictions,seconds,digest(path)


def check_table(path,records,verify):
    if verify or path.exists():
        ensure(rows(path)==[{k:str(v) for k,v in row.items()} for row in records],f"different {path.name}")
    else:
        table(path,records)


def finish(group,trace,calls,verify):
    trace.sort(key=lambda r:(r["episode"],r["step"]))
    data=pack(trace)
    lengths=validate(data,range(group*WIDTH+1,(group+1)*WIDTH+1))
    name=f"C{group}"
    path=DATA/f"{name}.npz"
    desc=DATA/f"{name}.json"
    if path.exists() or verify:
        with np.load(path,allow_pickle=False) as existing:
            for key,value in data.items():
                np.testing.assert_array_equal(value,existing[key])
    else:
        save_arrays(path,**data)
    check_table(DATA/f"{name}_steps.csv",trace,verify)
    check_table(DATA/f"{name}_calls.csv",calls,verify)
    meta=dict(arm="C",group=group,protocol=digest(PROTOCOL),lengths=lengths,
              successes=int(data["terminated"].sum()),actions=np.bincount(data["actions"],minlength=3).tolist(),
              data_sha256=digest(path),steps_sha256=digest(DATA/f"{name}_steps.csv"),
              calls_sha256=digest(DATA/f"{name}_calls.csv"))
    if desc.exists() or verify:
        ensure(read(desc)==meta,"rollout manifest changed")
    else:
        save(desc,meta)
    print("complete",name,lengths,meta["successes"],meta["actions"],flush=True)


def run_group(teacher,g,limit):
    states,envs,trace,calls={},{},[],[]
    baseline=series("A",g)
    try:
        for ep in range(g*WIDTH+1,(g+1)*WIDTH+1):
            envs[ep],states[ep]=reset(ep)
            np.testing.assert_array_equal(states[ep],baseline["observations"][baseline["episodes"]==ep][0])
        for step in range(1,HORIZON+1):
            if step>limit:
                return False
            episodes=list(states)
            predicted,sec,sha=teacher.query(g,step,episodes,list(states.values()))
            calls.append(dict(step=step,seconds=sec,count=len(episodes),sha256=sha))
            for ep,pred in zip(episodes,predicted):
                s=states[ep]
                ns,r,done,trunc,_=envs[ep].step(pred["action"])
                trace.append(dict(arm="C",episode=ep,step=step,x=float(s[0]),v=float(s[1]),
                                  x_next=float(ns[0]),v_next=float(ns[1]),reward=float(r),
                                  terminated=int(done),truncated=int(trunc),**pred))
                if done or trunc:
                    del states[ep]
                else:
                    states[ep]=ns
            if not teacher.verify:
                progress=dict(group=g,step=step,active=len(states),batch_seconds=round(sec,2),rows=len(trace),
                    goals=sum(r["terminated"] for r in trace),tokens=sum(r["generated_tokens"] for r in trace),
                    counts=np.bincount([r["action"] for r in trace],minlength=3).tolist(),
                    peak=max(r["x_next"] for r in trace),fallback=sum(r["fallback"] for r in trace),
                    peak_bytes=torch.cuda.max_memory_allocated(),free_bytes=torch.cuda.mem_get_info()[0])
                save(CACHE/"progress.json",progress)
                if step<=2 or step%10==0:print(progress,flush=True)
            if not states:
                break
        ensure(not states,"unfinished rollout")
        finish(g,trace,calls,teacher.verify)
        return True
    finally:
        for env in envs.values():
            env.close()


def panel(teacher):
    selection=read(REFERENCE/"selection.json")
    ensure(len(selection)==200,"state list")
    for stream in range(1,6):
        src=REFERENCE/("actions.csv" if stream==1 else f"repeats/r{stream}_actions.csv")
        a=rows(src)
        out,calls=[],[]
        for j in range(20):
            sub=selection[10*j:10*j+10]
            obs=[np.array([s["x"],s["v"]],dtype=np.float32) for s in sub]
            ids=[200*(s["episode"]-1)+s["step"] for s in sub]
            group=stream*20+j
            enc=original.encode(teacher.tok,"A",obs)
            with np.load(A_CACHE/f"calls/A{group}/001.npz",allow_pickle=False) as f:
                np.testing.assert_array_equal(f["ids"],enc["input_ids"].numpy())
                np.testing.assert_array_equal(f["episodes"],ids)
            preds,sec,sha=teacher.query(group,1,ids,obs)
            calls.append(dict(batch=j,group=group,seconds=sec,tokens=sum(p["generated_tokens"] for p in preds),
                              sha256=sha))
            for i,(s,p) in enumerate(zip(sub,preds)):
                r=a[10*j+i]
                ensure((int(r["episode"]),int(r["step"]),float(r["x"]),float(r["v"]),int(r["seed"]))==
                       (s["episode"],s["step"],s["x"],s["v"],p["seed"]),"unmatched panel")
                out.append(dict(episode=s["episode"],step=s["step"],x=s["x"],v=s["v"],seed=p["seed"],
                              A=int(r["A"]),C=p["action"],fallback_A=int(r["fallback_A"]),
                              fallback_C=p["fallback"],generated_tokens=p["generated_tokens"],
                              output_sha256=p["output_sha256"]))
            if not teacher.verify:
                save(CACHE/"panel_progress.json",dict(stream=stream,states=len(out),seconds=sec))
        check_table(PANEL/f"r{stream}_calls.csv",calls,teacher.verify)
        check_table(PANEL/f"r{stream}_actions.csv",out,teacher.verify)
        print("panel",stream,len(out),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true",help="only replay, never generate new tokens")
    p.add_argument("--inputs-only",action="store_true",help="audit tokenizer and metadata during download")
    p.add_argument("--through",type=int,choices=(1,2,3),default=3)
    p.add_argument("--steps",type=int,default=HORIZON)
    p.add_argument("--panel",action="store_true",help="also reproduce the five fixed state panels")
    opt=p.parse_args()
    ensure(1<=opt.steps<=HORIZON,"step cap")
    cfg=configuration(not opt.inputs_only)
    tok=tokenizer()
    print("A prompt and initial token IDs match across all 30 starts",flush=True)
    if opt.inputs_only:
        return
    if PROTOCOL.exists() or opt.verify:
        ensure(read(PROTOCOL)==cfg,"generation protocol changed")
    else:
        save(PROTOCOL,cfg)
    teacher=Teacher(tok,opt.verify)
    for g in range(opt.through):
        if not run_group(teacher,g,opt.steps):
            return
    if opt.panel:
        panel(teacher)
    print("Verified" if opt.verify else "Saved","14B",opt.through,"groups",flush=True)


if __name__=="__main__":
    main()
