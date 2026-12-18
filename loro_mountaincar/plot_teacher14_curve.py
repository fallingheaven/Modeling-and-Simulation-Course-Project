"""Regenerate the complete C14 learning curve from existing, verified rewards only."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from prompt_pair import SEEDS, digest, ensure, read
from teacher14_common import BASE, trained


OUT = BASE / "curve"
INK, SUB, GRID = "#112F41", "#456073", "#D9E3E8"
RAW, ROLL, BAND = "#C45116", "#00746D", "#FFF1E3"


def rewards():
    src = BASE / "analysis/b290"
    path = src / "online.csv"
    ensure(digest(path) == read(src/"verification.json")["files"][path.name], "online CSV hash")
    df = pd.read_csv(path)
    c = df[df.arm=="C"].pivot(index="block", columns="seed", values="reward")
    c = c.sort_index().sort_index(axis=1)
    np.testing.assert_array_equal(c.index, np.arange(1,291))
    np.testing.assert_array_equal(c.columns, SEEDS)
    for seed in SEEDS:
        folder = trained("C",seed,"b290")
        meta = read(folder/"progress.json")
        ensure(meta["status"]=="complete" and meta["completed"]==290 and
               meta["grad_step"]==60742 and meta["online_seed"]==seed+10000 and
               meta["curve_sha256"]==digest(folder/"curve.csv"), "incomplete or modified training run")
        run = pd.read_csv(folder/"curve.csv")
        ensure(run.phase.tolist()==["prefix"]*10+["online"]*290, "incorrect prefix")
        np.testing.assert_array_equal(run.point, np.arange(1,301))
        np.testing.assert_array_equal(run.reward.iloc[10:], c[seed])
    result = c.rename(columns=lambda s: f"seed_{s}")
    result.columns.name = None
    result.insert(0,"online_training_steps",200*c.index)
    result.insert(1,"paper_point",10+c.index)
    result["mean_reward"] = c.mean(axis=1)
    result["trailing_10"] = result.mean_reward.rolling(10,min_periods=10).mean().round(2)
    ensure(c.columns[(c>-200).any()].tolist()==[42073] and
           result.index[result.mean_reward>-200].tolist()==[180,183,184], "annotation positions changed")
    ensure(result.trailing_10.max()==-198.08 and (result.mean_reward.loc[185:]==-200).all(),
           "window statistics")
    return result


def minus(x, digits=0):
    return f"{x:.{digits}f}".replace("-", "−")


def series(ax, data, lo, hi, ticks, zoom=False):
    ax.set_xlim(lo-.3,hi+.3)
    ax.set_xticks(ticks)
    ax.set_ylim((-201.2,-188.3) if zoom else (-202.5,-167.8))
    ax.set_yticks([-200,-195,-190] if zoom else [-200,-190,-180,-170])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_: minus(x)))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7,colors=SUB,labelsize=10.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=GRID,lw=.85)
    if not zoom:
        ax.axvspan(175,195,fc=BAND,zorder=-2)
    ax.plot(data.index,data.mean_reward,color=RAW,lw=2.15,zorder=2)
    ax.plot(data.index,data.trailing_10,color=ROLL,lw=1.9,ls=(0,(4,2.5)),zorder=3)
    high = data[data.mean_reward>-200]
    ax.scatter(high.index,high.mean_reward,s=43 if zoom else 24,edgecolor="white",
               color=RAW,lw=.9,zorder=4)
    ax.set_xlabel("在线训练块",fontsize=11,color=SUB,labelpad=8)
    if zoom:
        ax.annotate("十块均值最高 −198.08", xy=(188,-198.08),xytext=(190.1,-193.5),
                    va="center",ha="center",color=ROLL,fontsize=10.6,
                    arrowprops=dict(arrowstyle="-",lw=1.1,color=ROLL))
        ax.set_ylabel("平均回报",fontsize=11,color=SUB,labelpad=10)
    else:
        ax.text(3,-169.2,"连续十块平均回报参考值 −170",va="bottom",color=SUB,fontsize=10)
        ax.annotate("第 180 块达到峰值 −190", xy=(180,-190),xytext=(166,-183.4),
                    ha="right",va="center",color=RAW,fontsize=11.4,weight="bold",
                    arrowprops=dict(arrowstyle="-",lw=1.15,color=RAW))
        ax.text(238,-197.55,"最后 106 块均为 −200",ha="center",color=SUB,fontsize=10.7)
        ax.set_ylabel("平均回报",fontsize=11,color=SUB,labelpad=10)


def plot(data):
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","DejaVu Sans"],"text.color":INK,
                         "axes.unicode_minus":False,"lines.solid_capstyle":"round",
                         "svg.fonttype":"path","svg.hashsalt":"teacher14-curve"})
    fig = plt.figure(figsize=(12,8),facecolor="white")
    fig.text(.055,.945,"14B 示范组的 DDQN 在线学习曲线",fontsize=20,weight="bold",va="top")
    fig.text(.055,.873,"五个种子各训练 290 块，每块交互 200 步后评估一局。回报越高，完成任务用的步数越少。",
             fontsize=11.3,color=SUB,va="top")
    lines = [Line2D([],[],lw=2.6,color=RAW),Line2D([],[],lw=2.3,color=ROLL,ls="--")]
    fig.legend(lines,["五种子均值","最近十块均值"],loc="upper right",bbox_to_anchor=(.961,.954),
               frameon=False,ncol=2,handlelength=2.2,handletextpad=.55,columnspacing=1.35,fontsize=11)
    full = fig.add_axes([.124,.55,.819,.25])
    series(full,data,1,290,[1,50,100,150,180,200,250,290])
    fig.text(.055,.396,"放大第 175–195 块",fontsize=14,weight="bold")
    inset = fig.add_axes([.124,.138,.406,.215])
    series(inset,data,175,195,[175,180,185,190,195],True)
    fig.text(.59,.396,"三次提前到顶都来自种子 42073",fontsize=14,weight="bold")
    table = fig.add_axes([.59,.143,.36,.211])
    table.set_xlim(0,1)
    table.set_ylim(0,1)
    table.axis("off")
    xs = [.117,.45,.839]
    for x,title in zip(xs,["在线块","42073 回报","五种子均值"]):
        table.text(x,.913,title,ha="center",va="center",color=SUB,fontsize=10.8)
    table.axhline(.788,color=GRID,lw=1.2)
    for i,(b,row) in enumerate(data[data.mean_reward>-200].iterrows()):
        y = .66-i*.247
        for j,(x,v) in enumerate(zip(xs,[str(b),minus(row.seed_42073),minus(row.mean_reward,1)])):
            table.text(x,y,v,ha="center",va="center",color=RAW if j==2 else INK,
                       fontsize=12,weight="bold" if j==2 else "normal")
        table.axhline(y-.123,color=GRID,lw=.85)
    fig.text(.055,.036,"种子 42069–42072 的回报全程为 −200。横轴不含前 10 局示范，十块均值从第 10 块开始计算。",
             color=SUB,fontsize=10.6)
    fig.savefig(OUT/"online_290_full.png",dpi=160)
    fig.savefig(OUT/"online_290_full.svg",metadata={"Date":None})
    plt.close(fig)


if __name__=="__main__":
    curve = rewards()
    OUT.mkdir(parents=True,exist_ok=True)
    curve.to_csv(OUT/"online_290_by_seed.csv",index=True,float_format="%.2f")
    plot(curve)
    print(curve.loc[curve.mean_reward>-200].to_string())
    print(f"Full mean {curve.mean_reward.mean():.6f}, best trailing 10 {curve.trailing_10.max():.2f}")
