"""Same-position comparison of the two prompts; no rollouts or DDQN updates.

This secondary check uses fixed pre-action states from the published data only.
It helps separate the response to wording from a change in where the car visits.
"""
import argparse
from collections import Counter

import numpy as np

from collect_prompt_pair import MANIFEST, cached_call, get_tokenizer, protocol, verify_weights
from prompt_pair import (ARMS, BASE, REFERENCE, digest, ensure, original_starts,
                         prompt, read, save, table)


OUT = BASE / "state_probe"


def choose():
    original_starts()  # verify released data digest
    with np.load(REFERENCE, allow_pickle=False) as data:
        states = data["observations"].reshape(30,200,2)
    selected = []
    for episode in range(11,31):
        x = states[episode-1]
        for side in (-1,1):
            indexes = np.flatnonzero(x[:,1]*side > 0)
            ensure(len(indexes) >= 5, "not enough states")
            for index in indexes[np.linspace(0,len(indexes)-1,5,dtype=int)]:
                selected.append((episode, int(index+1), x[index]))
    ensure(len(selected) == len(set((e,t) for e,t,_ in selected)) == 200, "selection count")
    return selected


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--select-only", action="store_true")
    args = cli.parse_args()
    inputs = choose()
    selection = [dict(episode=e,step=t,x=float(s[0]),v=float(s[1]),text=prompt("A",s)[1]["content"])
                 for e,t,s in inputs]
    out = OUT / "selection.json"
    if out.exists():
        ensure(read(out) == selection, "fixed states differ")
    else:
        ensure(not args.verify, "missing original selection")
        save(out, selection)
    print("states",len(selection),"distinct prompts",len(set(r["text"] for r in selection)),flush=True)
    if args.select_only:
        return
    ensure(read(MANIFEST)==protocol(verify_weights()), "different inference setup")
    tok, models = get_tokenizer(), []
    calls, actions = [], []
    for j in range(20):
        sub = inputs[10*j:10*j+10]
        ids = [200*(e-1)+t for e,t,_ in sub]
        responses = {}
        for arm in (ARMS if j%2==0 else ARMS[::-1]):
            returned, seconds, sha = cached_call(arm,20+j,1,ids,[s for _,_,s in sub],tok,models,args.verify)
            responses[arm] = returned
            calls.append(dict(batch=j,arm=arm,seconds=seconds,
                              tokens=sum(p["generated_tokens"] for p in returned),sha256=sha))
        for (episode, step, s), a, b in zip(sub,responses["A"],responses["B"]):
            ensure(a["seed"] == b["seed"], "unpaired random seed")
            actions.append(dict(episode=episode,step=step,x=float(s[0]),v=float(s[1]),seed=a["seed"],
                                A=a["action"], B=b["action"], fallback_A=a["fallback"],fallback_B=b["fallback"]))
        print("paired", len(actions),flush=True)
    metrics = []
    for direction in (-1,1):
        ref = [r for r in actions if r["v"]*direction>0]
        align = direction + 1
        counts = Counter((r["A"]==align,r["B"]==align) for r in ref)
        metrics.append(dict(motion="left" if direction<0 else "right",n=len(ref),
                            A_with_motion=counts[True,True]+counts[True,False],
                            B_with_motion=counts[True,True]+counts[False,True],
                            changed_toward=counts[False,True],changed_away=counts[True,False],
                            changed_choice=sum(r["A"]!=r["B"] for r in ref)))
    for filename, records in (("actions.csv",actions),("calls.csv",calls),("summary.csv",metrics)):
        f = OUT / filename
        if args.verify:
            from prompt_pair import rows
            ensure(rows(f) == [{k:str(v) for k,v in item.items()} for item in records], "audit failed")
        else:
            table(f, records)
    if not args.verify:
        save(OUT/"audit.json",dict(input=digest(out),protocol=digest(MANIFEST),source=digest(REFERENCE),
                                   script=digest(OUT.parents[2]/"probe_prompt_states.py")))
    print(metrics,flush=True)


if __name__ == "__main__":
    main()
