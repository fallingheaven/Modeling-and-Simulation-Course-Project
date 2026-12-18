"""Check the report package using a second, standard-library computation.

Requires the document Python (pypdf). Never loads torch checkpoints, creates an
environment, or calls a model. Use --record after reviewing a new edition.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from math import isclose
from pathlib import Path
import re
from statistics import mean
from urllib.parse import unquote

from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
STUDY=ROOT/"results/improvements/mechanism"
DOCS=PROJECT/"docs"
STEM="MountainCar复现与改进最终报告"
COVER=DOCS/(STEM+".md")
BOOK=PROJECT/"output/pdf"/(STEM+".pdf")
HTML=DOCS/"MountainCar轨迹回放.html"
REPORTS=[COVER,STUDY/"REPORT.zh-CN.md",STUDY/"全部实验索引.md",
         STUDY/"REPRODUCE.zh-CN.md",STUDY/"design.zh-CN.md",STUDY/"direction.zh-CN.md",
         STUDY/"starts320.zh-CN.md"]


def check(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def obj(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lookup(data,**fields):
    match=[r for r in data if all(r[k]==str(v) for k,v in fields.items())]
    check(len(match)==1,(fields,len(match)))
    return match[0]


def md_checks(p):
    body=p.read_text(encoding="utf-8-sig")
    check("\ufffd" not in body and "C14" not in body and "14B" not in body,p.name)
    check(body.count(chr(96)*3)%2==0,"code block "+p.name)
    nd=0
    for ln in body.splitlines():
        if ln.startswith("|"):
            if nd==0:
                nd=ln.count("|")
            check(ln.count("|")==nd,(p.name,ln))
        else:
            nd=0
    targets=re.findall(r"\]\(([^)]+)\)",body)
    for dest in targets:
        if "://" in dest:
            continue
        f=(p.parent/unquote(dest.split("#")[0])).resolve()
        check(f.is_relative_to(PROJECT) and (f.exists() or f==STUDY/"release.json"),(p.name,dest))
    return len(targets)


def curves():
    index=read(STUDY/"inventory/runs.csv")
    check(len(index)==len({v["folder"] for v in index})==280,"curve duplication")
    check(len({v["condition"] for v in index})==45 and
          sum(int(v["blocks"]) for v in index)==78600,"scope")
    check(not any("C14" in v["condition"] for v in index),"archived run")
    values={}
    for v in index:
        f=ROOT/v["folder"]/"curve.csv"
        check(sha(f)==v["curve_sha256"],str(f))
        rec=read(f)
        y=[int(float(z["reward"])) for z in rec if z["phase"]=="online"]
        check(len(y)==int(v["blocks"]) and all(-200<=r<=-1 for r in y),"incomplete "+str(f))
        for k,data in [("avg",y),("first10",y[:10]),("first50",y[:50]),("last50",y[-50:])]:
            check(isclose(float(v[k]),sum(data)/len(data),abs_tol=1e-9),(f,k))
        hit=next((i for i in range(10,len(y)+1) if sum(y[i-10:i])>=-1700),"")
        first=next((i for i in range(1,len(y)+1) if y[i-1]>-200),"")
        check(str(hit)==v["rolling170"] and str(first)==v["first"],"first event "+str(f))
        key=(v["condition"],int(v["seed"]))
        check(key not in values,key)
        values[key]=y
    effects=read(STUDY/"online/effects.csv")
    n=0
    for r in effects:
        if r["variant"]!="reset" or r["metric"]!="first50":
            continue
        a=r["arm"]
        seeds={"first":range(42069,42074),"confirm":range(42074,42079),"all":range(42069,42079)}[r["batch"]]
        v=[(sum(values["reset_"+a,s][:50])-sum(values[a,s][:50]))/50 for s in seeds]
        check(isclose(float(r["avg"]),mean(v),abs_tol=1e-10),("mean",r))
        check([sum(x>0 for x in v),sum(x==0 for x in v),sum(x<0 for x in v)]==
              [int(r[k]) for k in ("positive","tie","negative")],("signs",r))
        low=(sum(v)-max(v))/(len(v)-1)
        high=(sum(v)-min(v))/(len(v)-1)
        check(abs(float(r["loo_min"])-low)<1e-9 and abs(float(r["loo_max"])-high)<1e-9,("LOO",r))
        n+=1
    check(n==12,"matched cohorts")
    diffs=[(sum(values["RBC",s][:50])-sum(values["R",s][:50])-
            sum(values["M7BC",s][:50])+sum(values["M7",s][:50]))/50 for s in range(42069,42074)]
    check(diffs==[54.34,40.76,59.22,59.0,38.56],"objective contrast")
    return {"curves":len(index),"mean_interaction":mean(diffs),
            "mean_primary":mean((sum(values["reset_RBC",s][:50])-sum(values["RBC",s][:50]))/50
                                for s in range(42069,42079))}


def trajectories():
    seen=defaultdict(set)
    sums=defaultdict(lambda:[0,0,0,0,0])
    def key(r):
        return (r["kind"],r["arm"],int(r["seed"]),int(r["block"]))
    count=0
    with gzip.open(STUDY/"fixed/episodes.csv.gz","rt",encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            k=key(r)
            t=int(r["eval_seed"])
            check(t not in seen[k],"repeated start")
            seen[k].add(t)
            n,won=int(r["steps"]),int(r["success"])
            check((n==200 or won==1) and 1<=n<=200,"time budget")
            a,b,c=[int(r[q]) for q in ("left","right","coast")]
            check(a+b+c==min(n,100),"action budget")
            pair=int(a>0 and b>0)
            check(pair==int(r["both"])==int(float(r["push_switch"])>0),"two directions")
            for i,v in enumerate((n,won,pair,pair*won,float(r["gain"]))):
                sums[k][i]+=v
            count+=1
    check(count==61184 and len(seen)==956 and all(s==set(range(100000,100064)) for s in seen.values()),
          "trajectory inventory")
    for r in read(STUDY/"fixed/by_seed.csv"):
        n,won,both,success_both,gain=sums[key(r)]
        check(n/64==float(r["steps"]) and won==int(r["success"]) and both==int(r["both"]) and
              success_both==int(r["success_both"]) and abs(gain/64-float(r["gain"]))<1e-8,"trial aggregation")
    usersteps=sum(v[0] for k,v in sums.items() if k[0]!="reset" or k[3]!=0)
    j=obj(STUDY/"audit.json")
    check(usersteps==j["transitions"] and j["original_rollouts"]==24064,"step count")
    data=HTML.read_text(encoding="utf-8")
    payload=json.loads(data.split('id="archive-data" type="application/json">',1)[1].split("</script>",1)[0])
    check(not payload["preview"] and payload["n_steps"]==usersteps and
          payload["n_models"]==911 and len(payload["starts"])==64,"offline page")
    for k,(steps,total,*_) in sums.items():
        group,a,s,b=k
        category="keep" if group=="reset" and b==0 else group
        ids=payload["trials"][category+"/"+a][str(s)][str(b)]
        check(len(ids)==64 and sum(i%2 for i in ids)==total,"html counts")
    return {"steps":usersteps,"seen":len(seen),"aliased":j["aliased"],"models":payload["n_models"]}


def documents():
    files=[p for p in REPORTS]+[HTML,BOOK,STUDY/"audit.json",STUDY/"direction/audit.json",
                      STUDY/"starts320/audit.json",STUDY/"inventory/audit.json",STUDY/"figures/index.json"]
    refs=sum(md_checks(p) for p in REPORTS)
    doc=PdfReader(str(BOOK))
    check(len(doc.pages)==len(doc.outline)==6,"print pages")
    for i,(p,word) in enumerate(zip(doc.pages,
                     ["-147.95","5,990","50.38","125","双向施力","Adam"]),1):
        text=p.extract_text()
        check(word in text and "\ufffd" not in text and len(text)>455,(i,len(text),word))
        check("14B" not in text and "C14" not in text,"old branch")
        check(abs(float(p.mediabox.width)-595.2756)<.1 and abs(float(p.mediabox.height)-841.8898)<.1,"A4")
    for name in ["matched","behavior","adam","handoff","example"]:
        f=STUDY/"figures"/(name+".png")
        check(sha(f)==obj(STUDY/"figures/index.json")["files"][name],name)
        files.append(f)
    for n in ["reset_adam.py","launch_adam.py","replay_mechanism.py","mechanism_metrics.py",
              "summarize_mechanism.py","probe_policy_direction.py","check_adam_starts.py",
              "make_mechanism_inventory.py","mechanism_results.py","plot_mechanism.py",
              "make_motion_player.py","check_motion_player.cjs","templates/mountaincar_tracks.html",
              "build_mechanism_report.py","write_mechanism_reports.py","verify_mechanism_release.py",
              "tests/test_mechanism.py","tests/test_motion_browser.cjs"]:
        files.append(ROOT/n)
    return {"links":refs,"pages":len(doc.pages),"files":{p.relative_to(PROJECT).as_posix():sha(p) for p in files}}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--record",action="store_true")
    args=cli.parse_args()
    report={"online":curves(),"rollouts":trajectories(),"documents":documents()}
    p=STUDY/"release.json"
    if args.record:
        p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    check(obj(p)==report,"report package changed")
    print("OK",report["online"],report["rollouts"],"links",report["documents"]["links"])


if __name__=="__main__":
    main()
