"""Scientific figures from the measured trajectories and paired scores. No inference."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from mechanism_metrics import group_trials, observations, summarize_trials

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results/improvements"
BASE=OUT/"mechanism"
FIG=BASE/"figures"
WORK=ROOT/".runs/improvements/figure-preview"
FIRST=range(42069,42074)
INK="#153347"
MUTED="#496677"
RULE="#d4dfe3"
TEAL="#007568"
OCHRE="#b25215"
BLUE="#205d9b"
GREY="#708290"
VIOLET="#6553a0"
PUSH=[BLUE,"#9dabb3",OCHRE]
MARKS=[0,2,3,5,10,20,50,100,200,270]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def obj(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(ok,where):
    if not ok:
        raise ValueError(where)


def init():
    font_manager.findfont("Microsoft YaHei",fallback_to_default=False)
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False,
        "figure.facecolor":"white","figure.dpi":100,"savefig.dpi":215,"font.size":12.5,
        "text.color":INK,"axes.labelcolor":MUTED,"axes.titlecolor":INK,
        "xtick.color":MUTED,"ytick.color":MUTED})


def style(ax,grid="y"):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis=grid,color=RULE,lw=.82)


def signature(fig,text,note):
    fig.text(.016,.94,text,fontsize=17.2,fontweight="bold",va="center")
    fig.text(.016,.04,note,fontsize=11.8,color=MUTED,va="center")


def write(fig,path):
    fig.savefig(path,metadata={"Software":"MountainCar study"})
    plt.close(fig)


def old_data():
    data={}
    for sub,j,arms in [("analysis","manifest.json",("R","RD","RBC")),
                       ("archive32/analysis","audit.json",("M7","M7D","M7BC"))]:
        f=OUT/sub/"online.csv"
        check(obj(OUT/sub/j)["files"]["online"]==digest(f),"curve index")
        for r in read(f):
            a,s=r["arm"],int(r["seed"])
            if a not in arms or s not in FIRST:
                continue
            vs=data.setdefault((a,s),[])
            check(int(r["block"])==len(vs)+1,"block order")
            vs.append(float(r["reward"]))
    check(len(data)==30 and {len(x) for x in data.values()}=={270},"pilot sample")
    return {a:np.array([data[a,s] for s in FIRST]) for a,s in data if s==FIRST[0]}


def paired_curve(folder):
    src=old_data()
    fig,axes=plt.subplots(1,2,figsize=(10.75,4.65))
    fig.subplots_adjust(left=.083,right=.98,bottom=.205,top=.68,wspace=.235)
    signature(fig,"相同五对种子下的在线回报","每点为最近十块的平均回报，再对五个种子取均值。灰色虚线是达标阈值，回报越高越好。")
    lines=[("RBC","32B 行为克隆",TEAL,"-"),("RD","32B 动作监督",OCHRE,"-"),
           ("M7BC","7B 行为克隆",BLUE,(0,(5,3))),("R","32B 原版",GREY,(0,(1,2)))]
    handles=[]
    for j,(ax,end,subtitle,xticks) in enumerate(zip(axes,[50,270],["起步阶段","完整在线阶段"],
                                                  [[10,20,30,40,50],[10,50,100,150,200,270]])):
        style(ax)
        ax.axhline(-170,ls=(0,(5,4)),color=GREY,lw=1.2,zorder=1)
        for k,(a,name,c,ls) in enumerate(lines):
            v=np.convolve(src[a].mean(axis=0),np.ones(10)/10,"valid")
            xs=np.arange(10,end+1)
            ax.plot(xs,v[:len(xs)],lw=2.5 if k==0 else 2.1,color=c,linestyle=ls,zorder=5-k)
            if not j:
                handles.append(Line2D([],[],color=c,ls=ls,lw=2.5,label=name))
        ax.set_xlim(9,end+1)
        ax.set_ylim(-205,-100)
        ax.set_yticks([-200,-170,-140,-110])
        ax.set_xticks(xticks)
        ax.set_title(subtitle,fontsize=13.5,loc="left",pad=9,fontweight="bold")
        ax.text(1,1.066,"在线块",transform=ax.transAxes,ha="right",fontsize=11.5,color=MUTED)
    fig.legend(handles=handles,ncol=4,loc="center left",bbox_to_anchor=(.011,.835),
               columnspacing=1.42,handletextpad=.65,frameon=False,fontsize=12.5)
    write(fig,folder/"matched.png")


def load(arm,seed,b,kind="keep"):
    f=BASE/f"tracks/{kind}/{arm}_{seed}/b{b}.npz"
    tag=obj(f.with_suffix(".json"))
    check(tag["table"]==digest(f) and tag["seed"]==seed and tag["block"]==b and
          tag["arm"]==arm and tag["kind"]==kind,"track")
    with np.load(f,allow_pickle=False) as raw:
        return {k:raw[k] for k in raw.files}


def example(folder):
    data=[load("RBC",42069,b) for b in [0,10]]
    fig=plt.figure(figsize=(10.75,5.9))
    signature(fig,"从同一个起点出发，决策开始随运动变化","32B 行为克隆，训练种子 42069，评估起点 100000。第 10 块模型到顶后，轨迹和动作带在该步结束。")
    fig.legend(handles=[Line2D([],[],color=VIOLET,label="离线结束",lw=2.4),
                        Line2D([],[],color=TEAL,label="第 10 块",lw=2.4)]+
                       [Patch(facecolor=c,label=s) for c,s in zip(PUSH,["左推","滑行","右推"])],
               loc="center left",bbox_to_anchor=(.012,.856),frameon=False,ncol=5,
               handletextpad=.58,columnspacing=1.65)
    xp=[.132,.943]
    def panel(y,h):
        ax=fig.add_axes((xp[0],y,xp[1]-xp[0],h))
        style(ax,"both")
        ax.set_xlim(-.5,200.5)
        ax.set_xticks([0,25,50,75,100,125,150,175,200])
        ax.tick_params(labelbottom=False)
        return ax
    pos=panel(.53,.25)
    vel=panel(.3,.185)
    pos.axhline(.5,ls=(0,(4,4)),color=OCHRE,lw=1.4)
    pos.set_ylim(-1.28,.72)
    pos.set_yticks([-1.2,-.5,0,.5])
    vel.set_ylim(-.06,.064)
    vel.set_yticks([-.05,0,.05])
    for ax,caption in [(pos,"位置"),(vel,"速度")]:
        ax.text(-.148,.5,caption,fontsize=12.5,ha="left",va="center",transform=ax.transAxes,color=INK)
    strips=panel(.155,.086)
    strips.set_yticks([.5,1.5],["第 10 块","离线结束"])
    strips.set_ylim(0,2)
    strips.grid(visible=False,axis="y")
    strips.tick_params(labelbottom=True,pad=4)
    for i,(t,c) in enumerate(zip(data,[VIOLET,TEAL])):
        T=int(t["steps"][0])
        s=t["states"][0,:T+1]
        for j,ax in enumerate((pos,vel)):
            ax.plot(np.arange(T+1),s[:,j],lw=2.15,color=c)
        a=t["actions"][0,:T]
        boundaries=np.r_[0,np.flatnonzero(np.diff(a))+1,T]
        for start,end in zip(boundaries,boundaries[1:]):
            strips.barh(1.5-i,end-start,.65,left=start,color=PUSH[a[start]],edgecolor="none")
    x=data[1]["states"][0,:,0]
    check(np.nanargmin(x)==74 and data[1]["steps"][0]==125,"example")
    pos.scatter([74,125],[x[74],x[125]],color=TEAL,s=33,zorder=4)
    pos.text(129,.41,"125 步到顶",va="top",color=TEAL,fontweight="bold",fontsize=12)
    pos.text(109,-1.07,"第 74 步到达左边界",va="center",color=TEAL,fontsize=11.5)
    pos.text(198,-.37,"200 步未到顶",ha="right",color=VIOLET,fontsize=12)
    strips.text(1.031,-.26,"步",transform=strips.transAxes,ha="left",va="center",color=MUTED)
    write(fig,folder/"example.png")


def trace_groups(arm):
    rows=[]
    for b in MARKS:
        rr=[summarize_trials(observations(load(arm,s,b))) for s in FIRST]
        rows.append(group_trials(rr))
    return rows


def joint_motion(folder):
    fig,axes=plt.subplots(2,1,figsize=(10.75,6.45))
    fig.subplots_adjust(left=.084,right=.991,bottom=.181,top=.76,hspace=.46)
    signature(fig,"双向施力、蓄力与实际到顶的变化","每个时点各测 320 局。横轴标记保存的模型时点，间距不代表训练时长。离线对应第 0 块。")
    colors=[BLUE,TEAL,OCHRE]
    handles=[Patch(facecolor=BLUE,label="前 100 步双向施力占比"),Patch(facecolor=TEAL,label="200 步内到顶率"),
             Line2D([],[],color=OCHRE,lw=1.9,marker="o",label="前 100 步补足的能量差¹")]
    fig.legend(handles=handles,ncol=3,loc="center left",bbox_to_anchor=(.009,.856),
               handletextpad=.6,columnspacing=1.2,frameon=False,fontsize=12.5)
    for ax,arm in zip(axes,["RBC","M7BC"]):
        style(ax)
        y=trace_groups(arm)
        xs=np.arange(len(y))
        for i,key in enumerate(("both_pct","success_pct")):
            vs=np.array([r[key] for r in y])
            ax.bar(xs+(-.164 if i==0 else .164),vs,.295,color=colors[i],edgecolor="none")
        ax.plot(xs,[r["gain"] for r in y],lw=1.8,marker="o",markersize=6.4,
                color=OCHRE,zorder=3)
        ax.set_ylim(-6,107)
        ax.set_xticks(xs,["离线"]+list(map(str,MARKS[1:])))
        ax.set_yticks([0,50,100],["0%","50%","100%"])
        ax.set_xlim(-.5,len(xs)-.5)
        ax.set_title(("32B" if arm=="RBC" else "7B")+" 行为克隆",loc="left",fontsize=13.5,
                     fontweight="bold",pad=6)
        ax.text(1,1.07,"在线块",ha="right",color=MUTED,transform=ax.transAxes,fontsize=11.5)
    fig.text(.016,.088,"¹  各局从起点至第 100 步或提前到顶时的机械能变化，除以起点至终点的势能差，再取平均。",fontsize=11.6,color=MUTED)
    write(fig,folder/"behavior.png")


def differences(folder):
    fig,axes=plt.subplots(1,2,figsize=(10.75,4.7))
    fig.subplots_adjust(left=.092,right=.963,bottom=.225,top=.723,wspace=.30)
    signature(fig,"清空 Adam 对前 50 块平均回报的影响","32B 行为克隆。每行是一对训练种子，差值等于清空减继承。虚线表示该批五对的平均差。")
    source=read(BASE/"online/pairs.csv")
    values=[r for r in source if r["arm"]=="RBC" and r["variant"]=="reset" and r["control"]=="keep"]
    values.sort(key=lambda r:int(r["seed"]))
    check([int(r["seed"]) for r in values]==list(range(42069,42079)),"paired order")
    v=[float(r["first50"]) for r in values]
    cap=max(6,math.ceil(max(map(abs,v))*1.30))
    unit=2 if cap<9 else 5 if cap<21 else 10
    cap=math.ceil(cap/unit)*unit
    for i,ax in enumerate(axes):
        data=values[i*5:i*5+5]
        z=[float(r["first50"]) for r in data]
        style(ax,"x")
        ax.set_xlim(-cap,cap)
        ax.set_ylim(4.6,-.6)
        ax.set_xticks(np.linspace(-cap,cap,5))
        ax.set_xticklabels([f"{x:g}" if x<=0 else f"+{x:g}" for x in np.linspace(-cap,cap,5)])
        ax.set_yticks(np.arange(5),[r["seed"] for r in data])
        avg=np.mean(z)
        ax.axvline(0,linewidth=1.2,color=GREY)
        ax.axvline(avg,linewidth=1.6,color=VIOLET,ls=(0,(4,4)))
        for j,val in enumerate(z):
            c=TEAL if val>=0 else OCHRE
            ax.plot([0,val],[j,j],lw=2.35,color=c)
            ax.scatter([val],[j],color=c,s=50,zorder=3)
            ax.text(val+(.045 if val>=0 else -.045)*cap,j,f"{val:+.2f}",color=c,va="center",
                    ha="left" if val>=0 else "right",fontsize=11.7)
        ax.set_title(["首批五对","复核五对"][i],loc="left",pad=13,fontweight="bold",fontsize=13.6)
        ax.text(1,1.085,f"平均 {avg:+.3f} 分",color=VIOLET,ha="right",transform=ax.transAxes,fontsize=12.5)
    write(fig,folder/"adam.png")


def optimizer_curves(folder):
    curves=read(BASE/"online/curves.csv")
    data={}
    for r in curves:
        if r["arm"]=="RBC" and int(r["seed"]) in FIRST:
            y=data.setdefault((r["kind"],int(r["seed"])),[])
            check(int(r["block"])==len(y)+1,"optimizer score order")
            y.append(float(r["reward"]))
    check(len(data)==15 and {len(x) for x in data.values()}=={270},"head sample")
    fig,ax=plt.subplots(figsize=(10.75,4.35))
    fig.subplots_adjust(left=.085,right=.967,bottom=.237,top=.735)
    signature(fig,"同一批 32B 行为克隆模型的三种在线起点","各线为首批五种子最近十块均值。换头组合同时替换输出头、重置 Adam 并将目标网络同步到当前网络。")
    style(ax)
    ax.axhline(-170,ls=(0,(5,4)),color=GREY,lw=1.25)
    for k,cap,c,ls in [("keep","完整继承",TEAL,"-"),("reset","只清空 Adam",OCHRE,(0,(4,2))),
                        ("head","换头组合",VIOLET,"-")]:
        raw=np.asarray([data[k,s] for s in FIRST])
        ax.plot(np.arange(10,271),np.convolve(raw.mean(axis=0),np.ones(10)/10,"valid"),
                color=c,ls=ls,lw=2.4,label=cap)
    ax.set_xlim(9,271)
    ax.set_xticks([10,50,100,150,200,250,270])
    ax.set_ylim(-205,-95)
    ax.set_yticks([-200,-170,-140,-110])
    ax.text(1,1.06,"在线块",transform=ax.transAxes,va="bottom",ha="right",color=MUTED,fontsize=11.8)
    fig.legend(loc="center left",bbox_to_anchor=(.012,.82),ncol=3,frameon=False,fontsize=12.5)
    write(fig,folder/"handoff.png")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--preview",action="store_true")
    args=cli.parse_args()
    init()
    folder=WORK if args.preview else FIG
    folder.mkdir(parents=True,exist_ok=True)
    tasks=[paired_curve,example,joint_motion]
    names=["matched","example","behavior"]
    if not args.preview:
        manifest=obj(BASE/"audit.json")
        for file,info in manifest["tables"].items():
            check(digest(BASE/file)==info["sha256"],"input "+file)
        tasks.extend([differences,optimizer_curves])
        names.extend(["adam","handoff"])
    for task in tasks:
        task(folder)
    written={k:digest(folder/(k+".png")) for k in names}
    meta=dict(script=digest(Path(__file__)),files=written,preview=args.preview)
    (folder/"index.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    print(folder,",".join(written))


if __name__=="__main__":
    main()
