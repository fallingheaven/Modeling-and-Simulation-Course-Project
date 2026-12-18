"""Small, read-only access layer for checked results used in the final report."""
import csv
import hashlib
import json
from decimal import Decimal, ROUND_HALF_UP
from math import isclose
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DOCS=ROOT.parent/"docs"
OUT=ROOT/"results/improvements"
BASE=OUT/"mechanism"
TITLE="MountainCar复现与改进最终报告"
PDF=ROOT.parent/"output/pdf"/(TITLE+".pdf")
ARM={"M7":"7B 原版","M7D":"7B 动作监督","M7BC":"7B 行为克隆",
     "R":"32B 原版","RD":"32B 动作监督","RBC":"32B 行为克隆"}
KINDS={"keep":"完整继承","reset":"仅清空 Adam","head":"换头组合"}
NAMES={"first":"首批","confirm":"复核","all":"合计"}


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def obj(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok,detail):
    if not ok:
        raise ValueError(detail)


def one(rows,**expect):
    rr=[r for r in rows if all(r[k]==str(v) for k,v in expect.items())]
    check(len(rr)==1,(len(rr),expect))
    return rr[0]


def f(num,places=2,signed=False):
    # Round only for display, suppressing binary cancellation at decimal half steps.
    x=Decimal(str(round(float(num),10))).quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_UP)
    return format(x if x else abs(x),("+" if signed else "")+"."+str(places)+"f")


def d(num,places=2):
    return f(num,places,True)


def wins(r):
    return "/".join(r[k] for k in ("positive","tie","negative"))


def hits(r):
    if int(r["n_hit"])==0:
        return "未达标"
    return r["hit_min"]+(" 至 "+r["hit_max"] if r["hit_max"]!=r["hit_min"] else "")


def pairrange(r):
    return d(r["loo_min"])+" 至 "+d(r["loo_max"])


class Study:
    def __init__(self,preview=False):
        self.preview=preview
        self.fig=ROOT/".runs/improvements/figure-preview" if preview else BASE/"figures"
        self.parent=obj(OUT/"comparison/audit.json")
        check(self.parent["complete"] and self.parent["cases"]==235,"parent audit")
        p=OUT/"comparison/groups.csv"
        check(digest(p)==self.parent["files"]["groups"],"prior results")
        self.previous=read(p)
        self.teachers=read(OUT.parent/"teacher_prefix/summary.csv")
        self.budgets=read(OUT/"archive32/budgets/groups.csv")
        self.figures=obj(self.fig/"index.json")
        check(self.figures["script"]==digest(ROOT/"plot_mechanism.py") and
              self.figures["preview"]==preview,"figures")
        for name,sha in self.figures["files"].items():
            check(sha==digest(self.fig/(name+".png")),"figure "+name)
        for arm,count,total in [("7b",71,1148),("32b",1187,1642)]:
            r=one(self.teachers,arm=arm)
            check(int(r["push_left_while_left"])==count and int(r["leftward"])==total,"teacher "+arm)
        check(self.old("RBC","combined")["n170"]=="10" and self.old("R","combined")["early"]=="0",
              "starting claim")
        if preview:
            return
        self.audit=obj(BASE/"audit.json")
        check(self.audit["complete"] and self.audit["new_curves"]==45 and
              self.audit["registry"]==digest(OUT/"comparison/audit.json"),"mechanism report")
        for name,meta in self.audit["tables"].items():
            check(digest(BASE/name)==meta["sha256"],"mismatched data "+name)
        direction=obj(BASE/"direction/audit.json")
        check(direction["rollouts"]==digest(BASE/"audit.json") and
              direction["groups"]["sha256"]==digest(BASE/"direction/groups.csv"),"sign query")
        self.online=read(BASE/"online/groups.csv")
        self.fixed=read(BASE/"fixed/groups.csv")
        self.by_seed=read(BASE/"online/by_seed.csv")
        self.contrasts=read(BASE/"online/effects.csv")
        self.pairs=read(BASE/"online/pairs.csv")
        self.cross=read(BASE/"online/interaction.csv")
        self.transitions=read(BASE/"fixed/transitions.csv")
        self.mirrors=read(BASE/"direction/groups.csv")
        self.delta=self.effect()
        self.ka=self.score()
        self.ra=self.score("reset")
        self.hk=self.score("head",batch="first")
        self.verify()

    def old(self,a,c="initial"):
        return one(self.previous,arm=a,cohort=c)

    def score(self,k="keep",a="RBC",batch="all"):
        return one(self.online,kind=k,arm=a,batch=batch)

    def trial(self,b,k="keep",a="RBC",batch="all"):
        return one(self.fixed,arm=a,batch=batch,kind=k,block=b)

    def mirror(self,b,k="keep",a="RBC",batch="first",region="test"):
        return one(self.mirrors,arm=a,kind=k,block=b,batch=batch,region=region)

    def effect(self,batch="all",a="RBC",metric="first50",v="reset",c="keep"):
        return one(self.contrasts,batch=batch,variant=v,control=c,arm=a,metric=metric)

    def pair(self,k,s,a="RBC"):
        return one(self.by_seed,seed=s,kind=k,arm=a)

    def inter(self,k="keep",loss="BC",metric="first50"):
        return one(self.cross,kind=k,loss=loss,metric=metric)

    def changed(self,start,end,batch="first",a="RBC",k="keep"):
        return one(self.transitions,before=start,after=end,batch=batch,arm=a,kind=k)

    def verify(self):
        for a in ARM:
            for batch,old_batch in [("first","initial"),("all","combined"),("confirm","confirm")]:
                if a.startswith("M7") and batch!="first":
                    continue
                new=self.score("keep",a,batch)
                old=self.old(a,old_batch)
                for k in ("avg","first10","first50","last50","early","n"):
                    check(isclose(float(new[k]),float(old[k]),abs_tol=1e-9),(a,batch,k))
                for b,k in [(0,"fixed0"),(10,"fixed10"),(270,"fixedend")]:
                    check(self.trial(b,"keep",a,batch)["success"]==old[k],(a,batch,k))
        check(self.ra["n_hit"]=="10" and f(self.delta["avg"])=="0.17" and f(self.delta["low"])=="-18.76"
              and f(self.delta["high"])=="11.36","ten matched optimizer trials")
        check(self.inter()["positive"]=="5" and f(self.inter()["avg"],3)=="50.376","paired interaction")
        check(self.inter("reset")["positive"]=="5" and f(self.inter("reset")["avg"],3)=="48.968","reset response")
        check(self.trial(0,batch="first")["both"]=="50" and self.trial(5,batch="first")["both"]=="263" and
              self.trial(10,batch="first")["both"]=="271","early trajectories")
        check(self.trial(5,batch="first")["success"]=="258" and self.trial(10,"head",batch="first")["success"]=="64",
              "success counts")
        check(self.trial(5,"reset",batch="first")["success"]=="320" and
              self.trial(10,"reset",batch="first")["success"]=="253","early reset")
        check([self.trial(b,"reset")["success"] for b in (5,10)]==["421","549"],"Adam timing")
        extra=read(BASE/"starts320/groups.csv")
        check([(int(r["keep"]),int(r["reset"])) for r in extra]==[(0,0),(1088,1494),(850,863),(1461,1503)],
              "extra starts")
        check(self.trial(0,a="M7BC",batch="first")["only_right"]=="320" and
              self.trial(10,a="M7BC",batch="first")["only_left"]=="312","7b behavior")
        check(self.changed(10,50)["lost_goal"]=="121" and self.changed(10,50)["gained_goal"]=="37",
              "paired regressions")
        check(all(int(self.trial(0,"reset",a,"first")["success"])==0 for a in ("RBC","R","M7BC")),"zero")
        check(self.audit["interactions"]==2430000 and self.audit["updates"]==2418390,"new compute")
