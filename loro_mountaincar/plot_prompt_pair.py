"""Figures sourced only from validated MountainCar CSVs, with original seed pairs."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from prompt_pair import ARMS, BASE, DATA, SEEDS


COL = {"A":"#28639D", "B":"#BE5919"}
INK, LABEL, GRID, GOAL = "#102E43", "#496578", "#DBE5EB", "#008375"
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"font.size":11,
                     "axes.unicode_minus":False,"text.color":INK,"xtick.color":LABEL,
                     "ytick.color":LABEL,"axes.labelcolor":LABEL,"axes.labelpad":9,
                     "axes.axisbelow":True,"lines.solid_capstyle":"round"})


def chart(heading, caption):
    fig = plt.figure(figsize=(12,6.7),facecolor="white")
    fig.text(.062,.936,heading,fontsize=19,fontweight="bold",va="top")
    fig.text(.062,.85,caption,fontsize=11.5,color=LABEL,va="top")
    handles = [Line2D([],[],marker="o",markersize=8,ls="",color=COL["A"],label="A  原提示"),
               Line2D([],[],marker="o",markersize=8,ls="",color=COL["B"],label="B  加蓄力提示")]
    fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.961,.948),ncol=2,frameon=False,
               handletextpad=.25,columnspacing=1.05)
    return fig


def style(ax, text, axis="x"):
    ax.set_title(text,fontsize=13,loc="left",pad=16,color=INK,weight="bold")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis=axis,lw=.8,color=GRID)


def pair(ax, data, measure, title, labels, xlabel):
    style(ax,title)
    pair = data.pivot(index=labels,columns="arm",values=measure).sort_index()
    ys=np.arange(len(pair))
    for y, a, b in zip(ys,pair.A,pair.B):
        ax.plot([a,b],[y,y],lw=2,color="#A4B7C0",zorder=2)
    for name in ARMS:
        ax.scatter(pair[name],ys,color=COL[name],s=53,edgecolor="white",lw=.9,zorder=3)
    ties = np.isclose(pair.A,pair.B)
    if ties.any():
        ax.scatter(pair.A[ties],ys[ties],edgecolor=COL["A"],s=86,lw=1.5,facecolor="none",zorder=4)
    ax.set_ylim(len(ys)-.45,-.55)
    ax.set_yticks(ys,[str(s) for s in pair.index])
    ax.set_xlabel(xlabel)


def teachers():
    ep = pd.read_csv(BASE/"teachers/episodes.csv")
    tr = ep[ep.split == "train"].copy()
    phrase = "每条线连接同一起点的两次实测。最高位置越靠右，距离山顶越近。"
    fig=chart("加一句蓄力提示，小车能爬多远？",phrase)
    a=fig.add_axes([.095,.205,.423,.49])
    pair(a,tr,"peak","每局到达的最右位置","episode","水平位置")
    a.set_ylabel("示范局次")
    a.set_xlim(-.41,.555)
    a.set_xticks([-.4,-.2,0,.2,.4,.5])
    a.axvline(.5,color=GOAL,lw=1.6,ls="--")
    a.text(.475,4.4,"山顶 0.5",color=GOAL,ha="right",va="center",fontsize=11)
    b=fig.add_axes([.611,.205,.334,.49])
    pair(b,tr,"peak_speed","每局达到的最大速度","episode","速度绝对值")
    b.set_xlim(0,max(.034,1.09*tr.peak_speed.max()))
    fig.text(.062,.049,"前 10 局用于离线预训练。每局最多 200 步，两组均用同一份 7B 权重。",color=LABEL,fontsize=10.5)
    fig.savefig(BASE/"teachers.png",dpi=155)
    plt.close(fig)


def trajectory():
    fig=chart("相同起点下的爬坡过程","粗线是前 10 局的平均值，浅色区域覆盖这 10 局的最小值到最大值。")
    axes = [fig.add_axes([.096,.218,.39,.48]), fig.add_axes([.584,.218,.36,.48])]
    for arm in ARMS:
        df = pd.read_csv(DATA/f"{arm}0_steps.csv")
        for ax, key in zip(axes,("x_next","v_next")):
            values=df.pivot(index="step",columns="episode",values=key)
            if key == "v_next":
                values = values.abs()
            values = values.cummax().ffill()
            ax.fill_between(values.index,values.min(axis=1),values.max(axis=1),
                            alpha=.10,color=COL[arm],linewidth=0)
            ax.plot(values.index,values.mean(axis=1),lw=2.4,color=COL[arm])
    for ax,label in zip(axes,("截至当前步的最右位置","截至当前步的最大速度绝对值")):
        style(ax,label,"y")
        ax.set_xlim(0,200)
        ax.set_xticks([0,50,100,150,200])
        ax.set_xlabel("环境步")
    fig.text(.062,.05,"纵轴显示截至当前步的最好记录。实际到顶条件是位置达到 0.5。",fontsize=10.5,color=LABEL)
    fig.savefig(BASE/"trajectory.png", dpi=150)
    plt.close(fig)


def online(total):
    folder=BASE/"analysis"/f"b{total}"
    curves=pd.read_csv(folder/"online.csv")
    runs=pd.read_csv(folder/"by_seed.csv")
    fig=chart("提示词对在线学习的影响","只统计在线评估，去掉前十个示范回报。右图每行代表一对 DDQN 训练种子。")
    a=fig.add_axes([.092,.202,.452,.5])
    b=fig.add_axes([.673,.202,.267,.5])
    style(a,"五个种子的平均回报（最近 10 块）","y")
    plotted={}
    for name in ARMS:
        raw=curves[curves.arm==name].pivot(index="block",columns="seed",values="reward")
        means=raw.rolling(10).mean().mean(axis=1)
        plotted[name]=means
        a.plot(means.index,means,lw=2.3 if name=="A" else 1.9,color=COL[name],
               ls="-" if name=="A" else (0,(4.5,2.3)))
    a.axhline(-170,color=GOAL,ls=":",lw=1.2)
    a.text(10,-167,"达标参考  −170",color=GOAL,fontsize=10)
    a.set_xlim(0,total)
    if total==290:
        a.set_xticks([0,50,100,150,200,250,290])
    a.set_xlabel("在线训练块")
    a.set_ylim(-204,max(-148,curves.reward.max()+5))
    if total>290:
        a.axvline(290,color=LABEL,ls="--",lw=1)
        a.text(302,a.get_ylim()[1]-8,"主评估 290",color=LABEL,va="top",fontsize=10)
    if np.allclose(plotted["A"],plotted["B"],equal_nan=True):
        a.text(total*.5,-192,"两组曲线重合",ha="center",color=LABEL)
    elif max(vals.max() for vals in plotted.values()) < -195:
        a.text(total*.5,-186,"两组均值接近 −200",ha="center",color=LABEL)
    runs["rate"]=runs[f"goals_b{total}"]/64
    pair(b,runs,"rate",f"第 {total:,} 块的固定起点到顶率","seed","到顶比例")
    b.set_xlim(-.05,1.05)
    b.set_xticks([0,.25,.5,.75,1])
    b.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.text(.062,.046,"右图每行使用相同的 64 个起点，蓝圈包住橙点表示两组数值相同。达标以单个种子最近十块平均回报判断。",fontsize=10.1,color=LABEL)
    fig.savefig(BASE/f"online_{total}.png",dpi=155)
    plt.close(fig)


def events():
    folder=BASE/"analysis/b290"
    data=pd.read_csv(folder/"online.csv")
    runs=pd.read_csv(folder/"by_seed.csv")
    count=data.loc[data.reward>-200].groupby("arm").size()
    caption=(f"每组共 1,450 次在线评估，A 有 {count.get('A',0)} 次、B 有 {count.get('B',0)} 次"
             "比 200 步更早到顶。右图放大了平均回报的微小变化。")
    fig=chart("哪些评估提前到顶了？",caption)
    left=fig.add_axes([.092,.205,.417,.49])
    right=fig.add_axes([.643,.205,.292,.49])
    style(left,"提前到顶的单次评估回报","y")
    left.axhline(-200,color=LABEL,linewidth=1)
    left.set_xlim(0,298)
    left.set_ylim(-205,max(-145,data.reward.max()+8))
    left.set_xticks([0,50,100,150,200,250,290])
    left.set_xlabel("在线训练块")
    for arm in ARMS:
        group=data[(data.arm==arm) & (data.reward>-200)]
        left.scatter(group.block,group.reward,s=58,color=COL[arm],edgecolor="white",lw=.9,zorder=4)
    runs["mean_gain"]=runs.gain_above_floor/290
    pair(right,runs,"mean_gain","各训练种子的平均回报增量","seed","相对 −200 的平均增量（分）")
    lim=max(.01,runs.mean_gain.max())
    right.set_xlim(-.06*lim,1.13*lim)
    right.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
    fig.text(.062,.049,"左图仅标出回报高于 −200 的评估，横线为 −200。右图连线表示同一训练种子，蓝圈包住橙点表示相同。",color=LABEL,fontsize=10)
    fig.savefig(BASE/"events.png",dpi=155)
    plt.close(fig)


def directions():
    records=pd.read_csv(BASE/"analysis/b290/fixed_by_model.csv")
    fig=plt.figure(figsize=(12,6.7),facecolor="white")
    fig.text(.062,.936,"DDQN 在同一批起点上怎么开车？",fontsize=19,fontweight="bold",va="top")
    fig.text(.062,.85,"每一行汇总五个训练种子在 64 个固定起点上的全部动作，百分比按动作次数计算。",
             fontsize=11.5,color=LABEL,va="top")
    colors=["#006E70","#D6DFE4","#764790"]
    keys=["left","coast","right"]
    fig.legend(handles=[Line2D([],[],ls="",marker="s",color=c,markersize=10,label=t)
                        for c,t in zip(colors,["向左推","滑行","向右推"])],
               loc="upper right",bbox_to_anchor=(.961,.948),ncol=3,frameon=False,
               handletextpad=.25,columnspacing=1.05)
    for name,arm,offset in zip(["A   原提示","B   加蓄力提示"],ARMS,[.113,.579]):
        ax=fig.add_axes([offset,.19,.357,.525])
        style(ax,name)
        d=records[records.arm==arm].groupby("block")[keys].sum()
        d=d.div(d.sum(axis=1),axis=0)
        pos=np.arange(len(d))
        base=np.zeros(len(d))
        for k,c in zip(keys,colors):
            vals=d[k].to_numpy()
            ax.barh(pos,vals,left=base,color=c,height=.64)
            for y,start,val in zip(pos,base,vals):
                if val>.16:
                    label=f"{val:.1%}" if val<1 else "100%"
                    ax.text(start+.5*val,y,label,va="center",ha="center",fontsize=10,
                            color=INK if k=="coast" else "white")
            base+=vals
        ax.set_yticks(pos,["离线后" if not b else f"{b} 块" for b in d.index])
        ax.set_xlim(0,1)
        ax.set_ylim(len(d)-.5,-.5)
        ax.set_xticks([0,.25,.50,.75,1])
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.text(.062,.053,"第 50 块和第 100 块的动作偏好几乎相反。柱形表示整组分布，单局内如何换向还需结合状态判断。",
             fontsize=10.3,color=LABEL)
    fig.savefig(BASE/"directions.png",dpi=150)
    plt.close(fig)


def imitation():
    folder=BASE/"analysis/b290"
    action=pd.read_csv(folder/"actions.csv")
    controls=pd.read_csv(folder/"teacher_controls.csv")
    own=action[(action.arm==action.reference) & (action.block!=1)]
    fig=plt.figure(figsize=(12,6.7),facecolor="white")
    fig.text(.062,.936,"DDQN 跟着教师换向了吗？",fontsize=19,fontweight="bold",va="top")
    fig.text(.062,.85,"给模型看教师做决定前的状态，按教师当时选择的方向分别检查。每组取五个训练种子的均值。",
             fontsize=11.5,color=LABEL,va="top")
    left,right="#006E70","#764790"
    legend=[Line2D([],[],ls="",marker="s",color=left,markersize=10,label="左推命中率"),
            Line2D([],[],ls="",marker="s",color=right,markersize=10,label="右推命中率"),
            Line2D([],[],ls="",marker="o",color=INK,markersize=8,label="全部动作一致率")]
    fig.legend(handles=legend,loc="upper right",bbox_to_anchor=(.961,.948),ncol=3,frameon=False,
               handletextpad=.25,columnspacing=.9)
    for title,arm,offset in zip(["A  原提示","B  加蓄力提示"],ARMS,[.107,.574]):
        df=own[own.arm==arm]
        frame=df.groupby("block")[["agreement","left_recall","right_recall"]].mean()
        base=controls[(controls.reference==arm) & (controls.method=="always_right")].iloc[0]
        ax=fig.add_axes([offset,.205,.372,.49])
        style(ax,title+f"   ·   始终向右可达 {base.agreement:.1%} 一致率","y")
        pos=np.arange(len(frame))
        ax.bar(pos-.19,frame.left_recall,width=.32,color=left)
        ax.bar(pos+.19,frame.right_recall,width=.32,color=right)
        ax.scatter(pos,frame.agreement,s=62,color=INK,zorder=5,edgecolor="white",lw=1.2)
        ax.set_xticks(pos,["离线后" if not b else str(b) for b in frame.index])
        ax.set_xlabel("在线训练块")
        ax.set_ylim(-.02,1.035)
        ax.set_yticks([0,.25,.5,.75,1])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.text(.062,.05,"各自使用第 11–30 局留出示范。教师左推时，模型也向左推记为左推命中。总一致率还包括滑行。",
             fontsize=10.4,color=LABEL)
    fig.savefig(BASE/"agreement.png",dpi=150)
    plt.close(fig)


def repeated():
    folder=BASE/"state_probe/repeats"
    streams=pd.read_csv(folder/"by_stream.csv")
    scores=pd.read_csv(folder/"summary.csv")
    scores=scores[scores.motion=="left"].set_index("arm")
    fig=chart("同一状态问五次，Qwen 会重复左推吗？",
              "固定 100 个向左滑动的状态，每个状态问五次。两种提示使用相同的抽样种子，每轮换一批种子。")
    a=fig.add_axes([.096,.213,.367,.485])
    b=fig.add_axes([.592,.213,.351,.485])
    left=streams[streams.motion=="left"]
    observed=left.melt(id_vars=["stream"],value_vars=["A_with_motion","B_with_motion"],
                       var_name="arm",value_name="count")
    observed["arm"]=observed.arm.str[0]
    pair(a,observed,"count","每轮选择左推的状态数","stream","左推次数（每轮共 100 次）")
    a.set_ylabel("抽样轮次")
    a.set_xlim(0,15)
    a.set_xticks([0,3,6,9,12,15])
    style(b,"五次回答中的左推次数分布","y")
    pos=np.arange(6)
    for arm,offset in zip(ARMS,[-.19,.19]):
        counts=[int(scores.loc[arm,f"states_with_{j}"]) for j in pos]
        bars=b.bar(pos+offset,counts,color=COL[arm],width=.35)
        b.bar_label(bars,padding=3,fontsize=10,color=COL[arm])
    b.set_ylim(0,85)
    b.set_xticks(pos)
    b.set_xlabel("每个状态左推了几次")
    b.set_ylabel("状态数")
    fig.text(.062,.053,"五次中至少三次向左推的状态，原提示有 1 个，蓄力提示有 2 个。每轮复用相同状态。",
             fontsize=10.4,color=LABEL)
    fig.savefig(BASE/"repeatability.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--total",type=int,choices=(290,1000))
    args=cli.parse_args()
    teachers()
    trajectory()
    if args.total:
        online(args.total)
        if args.total == 290:
            events()
            directions()
            if (BASE/"analysis/b290/actions.csv").exists():
                imitation()
            if (BASE/"state_probe/repeats/summary.csv").exists():
                repeated()
