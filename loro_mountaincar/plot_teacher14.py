"""Read the audited numeric tables for the C14 figures. Never fit or generate."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from prompt_pair import ROOT, SEEDS, digest, ensure, read, save
from teacher14_common import BASE, LABELS, PANEL
from verify_teacher14 import check_files

BLUE, ORANGE, TEAL = "#2A619B","#BF5316","#007767"
INK, SUB, GRAY = "#132E42","#4B6376","#DDE6EA"
COL = {"A":BLUE,"C":ORANGE}
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"font.size":11,
                     "axes.unicode_minus":False,"text.color":INK,"xtick.color":SUB,
                     "ytick.color":SUB,"axes.labelcolor":SUB,"axes.labelpad":8,
                     "axes.axisbelow":True,"lines.solid_capstyle":"round"})


def start(title,subtitle,handles=None,height=7.1):
    fig = plt.figure(figsize=(12,height),facecolor="white")
    fig.text(.06,.947,title,fontsize=19,fontweight="bold",va="top")
    fig.text(.06,.864,subtitle,fontsize=11.5,color=SUB,va="top")
    if handles is None:
        handles = [(BLUE,"7B"),(ORANGE,"14B")]
    marks = [Line2D([],[],marker="o",markersize=8,ls="",color=c,label=name) for c,name in handles]
    fig.legend(handles=marks,loc="upper right",bbox_to_anchor=(.96,.953),ncol=len(handles),frameon=False,
               handletextpad=.32,columnspacing=1.2)
    return fig


def style(ax,heading,axis="x"):
    ax.set_title(heading,fontsize=13,loc="left",pad=14,color=INK,weight="bold")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis=axis,lw=.8,color=GRAY)


def finish(fig,name,note):
    fig.text(.06,.045,note,color=SUB,fontsize=10.4)
    fig.savefig(BASE/(name+".png"),dpi=160)
    plt.close(fig)


def teachers():
    site = BASE/"teachers"
    check_files(site,read(site/"audit.json"))
    eps = pd.read_csv(site/"episodes.csv")
    n = len(eps)//2
    eps["left_ratio"] = eps.left_when_left/eps.moving_left
    ensure(n==30,"expected all 30 episodes")
    fig = start("同一批起点，换成 14B 会怎样？",
                "每条线连接同一个起点的两次实测。前 10 局用作示范，后 20 局留出。",height=9.1)
    for x,w,key,title in [(.12,.38,"peak","每局爬到的最右位置"),(.59,.35,"left_ratio","向左滑时选择左推的比例")]:
        ax = fig.add_axes([x,.138,w,.615])
        style(ax,title)
        both = eps.pivot(index="episode",columns="arm",values=key).sort_index()
        ax.axhspan(.5,10.5,color="#F0F6FA",zorder=-2)
        ax.axhline(10.5,color="#B8C8D2",lw=1)
        for i,row in both.iterrows():
            ax.plot([row.A,row.C],[i,i],lw=1.65,color="#A5B7C4",zorder=2)
        for a in LABELS:
            ax.scatter(both[a],both.index,s=35,c=COL[a],edgecolors="white",lw=.6,zorder=3)
        ax.set_ylim(n+.6,.4)
        ax.set_yticks([1,5,10,15,20,25,30])
        if key=="peak":
            ax.set_ylabel("第几局")
            ax.set_xlim(-.412,.064)
            ax.set_xticks([-.4,-.3,-.2,-.1,0,.05])
            ax.set_xlabel("水平位置（山顶在图外的 0.5 处）")
        else:
            ax.set_xlim(-.004,.124)
            ax.set_xticks(np.arange(0,.121,.03))
            ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.set_xlabel("左推动作数 / 左滑步数")
    finish(fig,"teachers","原提示、8 位推理和 200 步上限保持不变。左滑按动作前的实际速度小于零判断，零速状态不计。")


def movement(total):
    frame = pd.read_csv(BASE/"transfer/choices.csv",dtype={"actions":str})
    sums = pd.read_csv(PANEL/"summary.csv")
    blocks = [0,10,50,100,200,290]+([500,1000] if total==1000 else [])
    fig = start("学生能否根据滑动方向换向？",
                "给教师和学生看同样的 100 个左滑和 100 个右滑状态。两种比例都高，才说明两侧都能顺势推。",
                [(TEAL,"左滑时左推"),(ORANGE,"右滑时右推")])
    for arm,x,title in [("A",.161,"7B 示范"),("C",.618,"14B 示范")]:
        ax = fig.add_axes([x,.183,.319,.537])
        style(ax,title)
        df = frame[(frame.arm==arm)&(frame.offline==3000)]
        teacher = sums[sums.arm==arm].set_index("motion")
        ys = np.arange(len(blocks)+1)
        ax.axhspan(-.55,.55,color="#F1F6F8",zorder=-1)
        for key,side,offset,c in [("left_when_left","left",-.155,TEAL),("right_when_right","right",.155,ORANGE)]:
            means = df.groupby("block")[key].mean()
            vals = [teacher.loc[side,"rate"]*100]+[means[b] for b in blocks]
            ax.barh(ys+offset,vals,height=.26,color=c)
            for y,v in zip(ys+offset,vals):
                ax.text(v+1.4 if v<82 else v-1.4,y,f"{v:.1f}",ha="left" if v<82 else "right",
                        va="center",fontsize=9,color=c if v<82 else "white")
        ax.set_yticks(ys,["教师","离线后"]+[f"第 {b} 块" for b in blocks[1:]])
        ax.set_ylim(len(ys)-.4,-.6)
        ax.set_xlim(0,101)
        ax.set_xticks(np.arange(0,101,25))
        ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    finish(fig,"movement","教师取五轮抽样平均，学生取五个训练种子的平均。每个柱子表示对应方向的比例，单位为百分比。")


def online(total):
    src = BASE/f"analysis/b{total}"
    check_files(src,read(src/"verification.json"))
    t = pd.read_csv(src/"online.csv")
    f = pd.read_csv(src/"fixed_by_model.csv")
    above = t[t.reward>-200].sort_values("block")
    ensure((above.arm=="C").all() and above.seed.nunique()==1 and
           f.goals.sum()==0 and total==290,"figure requires observed event pattern")
    selected = int(above.seed.iloc[0])
    fig = start("三次提前到顶，都来自同一个种子",
                "只计算首轮 290 块的在线评估。左图是每个种子的平均回报相对 −200 提高了多少，右图放大提前到顶的时段。")
    ax = fig.add_axes([.125,.22,.338,.49])
    style(ax,"每次评估平均节省的步数")
    x = t.groupby(["seed","arm"]).reward.mean().unstack()+200
    y = np.arange(len(x))
    for a,dy in (("A",-.125),("C",.125)):
        ax.scatter(x[a],y+dy,c=COL[a],s=53,edgecolor="white",lw=.6,zorder=3)
    for i,v in enumerate(x.C):
        if v:
            ax.text(v-.017,i+.125,f"{v:.3f}",ha="right",va="center",color=ORANGE,weight="bold")
        else:
            ax.text(.015,i,"均为 0",va="center",color=SUB,fontsize=10)
    ax.set_yticks(y,[str(s) for s in x.index])
    ax.set_ylim(len(y)-.42,-.58)
    ax.set_xlim(-.018,.365)
    ax.set_xlabel("节省步数（越多越好）")
    ax.set_ylabel("建模种子")
    ax.set_xticks([0,.1,.2,.3])
    ax = fig.add_axes([.565,.22,.385,.49])
    style(ax,f"种子 {selected} 的逐块回报","y")
    window=t[(t.seed==selected)&t.block.between(175,190)]
    for a in LABELS:
        w=window[window.arm==a]
        if a=="A":
            ax.axhline(-200,color=BLUE,lw=2.2)
        else:
            ax.vlines(w.block,-200,w.reward,lw=2,color=ORANGE)
            ax.scatter(w.block,w.reward,s=38,c=ORANGE,edgecolors="white",lw=.55,zorder=5)
    for r in above.itertuples():
        ax.annotate(f"−{int(-r.reward)}",(r.block,r.reward),xytext=(0,10),textcoords="offset points",
                    ha="center",color=ORANGE,fontsize=11,weight="bold")
    ax.set_xticks([175,180,183,186,190])
    ax.set_xlabel("在线训练块")
    ax.set_xlim(174.6,190.4)
    ax.set_yticks([-200,-180,-160,-140])
    ax.set_ylim(-205,-139)
    finish(fig,"online_290","第 180、183、184 块分别用 150、156、198 步。其余在线评估均为 −200，包含超时或恰好第 200 步到顶的可能。")


def transient():
    site = BASE/"first_success"
    check_files(site,read(site/"audit.json"))
    check_files(BASE/"diagnostics",read(BASE/"diagnostics/audit.json"))
    eps = pd.read_csv(site/"episodes.csv")
    ex = pd.read_csv(BASE/"diagnostics/example.csv")
    seed = int(ex.eval_seed.iloc[0])
    test = eps[eps.block==180]
    good = int(test.success.sum())
    later = eps[eps.block==200]
    ensure(later.right.sum()==64000 and len(test)==320,"trajectory summary")
    fig = start("同一个学生，第 180 块会爬坡，第 200 块只向右推",
                f"14B 示范组，种子 42073。另取 320 个起点，第 180 块到顶 {good} 次，第 200 块到顶 0 次。",
                [(TEAL,"第 180 块"),(ORANGE,"第 200 块")])
    ax=fig.add_axes([.121,.22,.35,.495])
    style(ax,"同一批起点的用步","y")
    ax.axhline(200,color=ORANGE,lw=2.3,zorder=1)
    ax.scatter(test.start,-test.reward,s=15,color=TEAL,alpha=.65,edgecolor="none",zorder=3)
    ax.set_xlim(-.604,-.396)
    ax.set_xticks([-.6,-.55,-.5,-.45,-.4])
    ax.set_ylim(137,207)
    ax.set_yticks([140,160,180,200])
    ax.text(-.403,196,"第 200 块全部超时",ha="right",va="top",color=ORANGE,fontsize=10)
    ax.set_xlabel("小车初始位置")
    ax.set_ylabel("实际步数（超时记 200）")
    ax=fig.add_axes([.591,.22,.357,.495])
    style(ax,f"同一个起点的轨迹（{seed}）","y")
    ax.axhline(.5,color=SUB,lw=1.2,ls="--")
    ax.text(2,.536,"山顶",color=SUB,fontsize=10.5)
    for b,color in [(200,ORANGE),(180,TEAL)]:
        d=ex[ex.block==b]
        x=[d.x.iloc[0],*d.x_next]
        ax.plot(range(len(x)),x,color=color,lw=2.45)
        ax.scatter(len(d),x[-1],c=color,s=42,zorder=5)
        ax.annotate(f"{len(d)} 步",(len(d),x[-1]),xytext=(-8,8),textcoords="offset points",
                    color=color,ha="right",fontsize=10.5)
    ax.set_xticks([0,50,100,150,200])
    ax.set_xlim(-4,206)
    ax.set_ylim(-1.16,.75)
    ax.set_yticks([-1,-.5,0,.5])
    ax.set_xlabel("环境步数")
    ax.set_ylabel("小车水平位置")
    finish(fig,"first_success","第 180 块因第一次提前到顶而入选。右图按评估种子顺序取该模型首个成功起点，不能代表全部起点。")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--total",type=int,choices=(290,1000),default=290)
    total = p.parse_args().total
    teachers()
    movement(total)
    online(total)
    transient()
    save(BASE/"plots.json",dict(total=total,script=digest(ROOT/"plot_teacher14.py"),
         files={p.name:digest(p) for p in sorted(BASE.glob("*.png"))}))
