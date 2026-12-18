"""Build a de-duplicated results index. Read-only on all training folders.

The previous comparison registry includes one archived branch. The score-continuity
registry includes three repeated references. New optimizer readouts re-use 60
curves. Index by source and condition so none of these are counted twice.
"""
import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
from statistics import mean

from mechanism_results import ARM, BASE, OUT, ROOT, TITLE, check, digest, f, obj, one, read
from status_improvements import cases
from verify_improvements import measure
from write_improvement_tables import ARCHIVE_ONLY, MEANING, TITLES

CONT=OUT/"jev_score/continuity"
INDEX=BASE/"inventory"
DIRECTIONS={a:g for g,aa in TITLES.items() for a in aa.split() if a not in ARCHIVE_ONLY}
DIRECTIONS["JSboth"]="公开评分、等长裁剪和成功示范"
NAMES={**MEANING,"JSboth":"两阶段评分"}
for code,name in ARM.items():
    DIRECTIONS["reset_"+code]="仅清空 Adam"
    NAMES["reset_"+code]=name


def row(code,s,n,path,sha,success,source,reused):
    check(code in DIRECTIONS and code not in ARCHIVE_ONLY,(code,s))
    flag=obj(path/"progress.json")
    check(flag["status"]=="complete" and flag["completed"]==n==flag["online_blocks"] and
          flag["online_seed"]==s+10000 and flag["seed"]==s and
          sha==digest(path/"curve.csv")==flag["curve_sha256"],"curve file "+str(path))
    curve=read(path/"curve.csv")
    y=[float(r["reward"]) for r in curve if r["phase"]=="online"]
    check(len(y)==n and all(x.is_integer() and -200<=x<0 for x in y),"pure online range")
    m=measure(y)
    base=dict(group=DIRECTIONS[code],method=NAMES[code],condition=code,source=source,
              reused_previous_run=int(reused),seed=s,online_seed=s+10000,blocks=n,
              first10=mean(y[:10]),first50=mean(y[:50]),**m,**success,
              folder=path.relative_to(ROOT).as_posix(),curve_sha256=sha)
    return base


def previous():
    manifests={k:obj(p/"audit.json") for k,p in (("parent",OUT/"comparison"),("continuity",CONT))}
    past=[(a,s,n,p,t,"parent",r) for _,a,s,n,p,t,r in cases() if a not in ARCHIVE_ONLY]
    for s in range(42069,42074):
        root=CONT/str(s)
        past.append(("JSboth",s,290,root/"run",root/"tests","continuity",False))
    for a,s,n,p,t,src,reuse in past:
        r=obj(t/"summary.json")
        check(digest(t/"summary.json")==manifests[src]["inputs"][a+"_"+str(s)] and
              r["files"]["fixed"]==digest(t/"fixed.csv"),"reference trial "+str(t))
        trials=read(t/"fixed.csv")
        values={}
        for b,k in [(0,"fixed0"),(10,"fixed10"),(50,"fixed50"),(n,"fixedend")]:
            selected=[t for t in trials if int(t["block"])==b]
            check([int(t["eval_seed"]) for t in selected]==list(range(100000,100064)),"fixed trials")
            values[k]=sum(t["success"]=="True" for t in selected)
        yield row(a,s,n,p,r["source"],values,src,reuse)


def additional():
    manifest=obj(BASE/"audit.json")
    t=BASE/"fixed/by_seed.csv"
    check(manifest["complete"] and digest(t)==manifest["tables"]["fixed/by_seed.csv"]["sha256"],
          "Adam table")
    fixed=read(t)
    for name,tag in manifest["sources"].items():
        if not name.startswith("reset/"):
            continue
        a,s=name.split("/")[1].split("_")
        values={k:int(one(fixed,arm=a,kind="reset",seed=s,block=b)["success"])
                for b,k in [(0,"fixed0"),(10,"fixed10"),(50,"fixed50"),(270,"fixedend")]}
        yield row("reset_"+a,int(s),270,ROOT/tag["folder"],tag["curve"],values,"reset",False)


def collect(prior_only):
    raw=list(previous())
    check(len(raw)==235 and len(set(r["condition"] for r in raw))==39 and
          sum(r["blocks"] for r in raw)==66450 and sum(r["reused_previous_run"] for r in raw)==12,
          "previous scope")
    if not prior_only:
        raw+=list(additional())
        check(len(raw)==280 and sum(r["blocks"] for r in raw)==78600,"overall count")
    check(len({r["folder"] for r in raw})==len({(r["condition"],r["seed"]) for r in raw})==len(raw),
          "duplicated trial")
    by=defaultdict(list)
    for r in raw:
        by[r["condition"]].append(r)
    reference=read(OUT/"comparison/groups.csv")+[r for r in read(CONT/"groups.csv") if r["arm"]=="JSboth"]
    new=read(BASE/"online/groups.csv") if not prior_only else []
    groups=[]
    runs=[]
    for a in DIRECTIONS:
        if a not in by:
            check(prior_only and a.startswith("reset_"),"missing group "+a)
            continue
        rr=sorted(by[a],key=lambda r:r["seed"])
        n=len(rr)
        runs+=rr
        check(n in (5,10) and [r["seed"] for r in rr]==list(range(42069,42069+n)) and
              len(set(r["blocks"] for r in rr))==1,"seeds or budget")
        hits=[r["rolling170"] for r in rr if r["rolling170"] is not None]
        record=dict(group=DIRECTIONS[a],condition=a,method=NAMES[a],n=n,blocks=rr[0]["blocks"],
                    **{k:mean(r[k] for r in rr) for k in ("first10","first50","avg","last50","last10")},
                    **{k:sum(r[k] for r in rr) for k in ("early","fixed0","fixed10","fixed50","fixedend")},
                    evals=n*rr[0]["blocks"],tests=n*64,hits=len(hits),hit_min=min(hits,default=None),
                    hit_max=max(hits,default=None))
        if a.startswith("reset_"):
            ref=one(new,kind="reset",arm=a[6:],batch="all" if n==10 else "first")
            check(len(hits)==int(ref["n_hit"]),"new hit count")
        else:
            ref=one(reference,arm=a,cohort="combined" if n==10 else "initial")
            check(len(hits)==int(ref["n170"]),"prior hit count")
            for k in ("fixed0","fixed10","fixedend"):
                check(record[k]==int(ref[k]),(a,k))
        for k in ("avg","early","first50","first10","last50","n"):
            check(abs(float(ref[k])-record[k])<1e-8,(a,k))
        groups.append(record)
    return runs,groups


def markdown(data):
    lines=["# 复现后改进实验总索引","",
        "按实验条件汇总，45 个条件共 280 条独立存档的在线曲线、78,600 个训练块。每个条件占一行。两批种子合计只计一次，历史归档分支不计。原论文复现的长段实验另见[原版报告](../../../../docs/MountainCar复现实验总报告.md)。","",
        "[最终结论](../../../../docs/"+TITLE+".md) · [Adam 配对与轨迹](REPORT.zh-CN.md) · [逐种子与来源](inventory/runs.csv) · [按组汇总](inventory/groups.csv) · [原阶段的分批对照](../全部对照.md)","",
        "回报越高越好。前 50 块、全段、末 50 块均为纯在线回报均值。达标列是最近十块均值至少一次达到 -170 的模型数。四列到顶数按每个模型相同 64 个起点复测。每个时点的分母分别为五种子 320 局、十种子 640 局。","",
        "各组的示范来源、步数和奖励并不完全相同。适合直接比较的是同一批种子、相同预算下改变一个因素的组合。作者 7B 与 32B 的主对照请取首批 42069 至 42073，见[最终报告](../../../../docs/"+TITLE+".md)。"]
    for g in dict.fromkeys(r["group"] for r in data):
        lines.extend(["","## "+g,"",
            "| 条件 | 训练块 | 前 50 块 | 全段 | 末 50 块 | 达标 | 在线前到顶 | 第 10 块 | 第 50 块 | 末块 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for r in data:
            if r["group"]!=g:
                continue
            name=r["condition"]+" "+r["method"]
            values=[name,r["blocks"],f(r["first50"]),f(r["avg"]),f(r["last50"]),
                    str(r["hits"])+"/"+str(r["n"]),r["fixed0"],r["fixed10"],r["fixed50"],r["fixedend"]]
            lines.append("| "+" | ".join(map(str,values))+" |")
    return "\n".join(lines)+"\n"


def emit(target,content,verify):
    if verify:
        check(target.read_bytes()==content,str(target))
    else:
        target.parent.mkdir(parents=True,exist_ok=True)
        temp=target.with_suffix(target.suffix+".tmp")
        temp.write_bytes(content)
        temp.replace(target)
    return digest(target)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    cli.add_argument("--prior-check",action="store_true")
    arg=cli.parse_args()
    raw,groups=collect(arg.prior_check)
    print("VERIFIED",len(groups),"conditions",len(raw),"trials",sum(r["blocks"] for r in raw),"online blocks")
    if arg.prior_check:
        return
    manifest={"script":digest(Path(__file__)),"study":digest(BASE/"audit.json")}
    for name,records in (("runs",raw),("groups",groups)):
        out=io.StringIO(newline="")
        writer=csv.DictWriter(out,fieldnames=list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
        manifest[name]=emit(INDEX/(name+".csv"),out.getvalue().encode("utf-8-sig"),arg.verify)
    manifest["table"]=emit(BASE/"全部实验索引.md",markdown(groups).encode("utf-8"),arg.verify)
    emit(INDEX/"audit.json",(json.dumps(manifest,indent=2)+"\n").encode("utf-8"),arg.verify)


if __name__=="__main__":
    main()
