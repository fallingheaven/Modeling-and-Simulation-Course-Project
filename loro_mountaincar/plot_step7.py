"""Figures for the selected 7B signal, separating its screening seed."""
import numpy as np
import pandas as pd

from plot_step5 import ROOT, BLUE, PURPLE, TEAL, ORANGE, GREY, SOFT, SEEDS, plt, save, style, title
from plot_step56_results import heat

BASE = ROOT/"results/step7_gpu251"
DATA = BASE/"analysis"
ORDER = ["7b_20_1000","7b_10_1000","7b_20_3000","7b_10_3000","random_20_1000","random_10_1000"]
LABELS = ["7B · 20 局 · 1,000 步","7B · 10 局 · 1,000 步","7B · 20 局 · 3,000 步",
          "7B · 10 局 · 3,000 步","随机 · 20 局 · 1,000 步","随机 · 10 局 · 1,000 步"]


def seeds():
    df = pd.read_csv(DATA/"by_seed.csv")
    early = df.pivot(index="arm",columns="seed",values="area270").loc[ORDER,SEEDS].to_numpy()
    all_five = df.pivot(index="arm",columns="seed",values="score").loc[ORDER,SEEDS].to_numpy()+60000
    assert np.isfinite(early).all() and np.isfinite(all_five).all()
    top=max(1,early.max(),all_five.max())
    fig,axes=plt.subplots(1,2,figsize=(13.4,6.45),sharey=True)
    fig.subplots_adjust(left=.188,right=.973,top=.684,bottom=.205,wspace=.09)
    title(fig,"20 局、1,000 步的表现能在其他种子上重复吗？",
          "数值为相对全程 -200 的总分增量   /   各列为建模种子   /   42069 用于选出配置，虚线右侧为另四个种子")
    cols=list(map(str,SEEDS))
    for ax,table,label in zip(axes,[early,all_five],
                              ["首轮前 270 个在线点，基准 -54,000","五轮 300 点得分均值，基准 -60,000"]):
        heat(fig,ax,table,LABELS,cols,label,top)
        ax.axhline(3.5,color="white",lw=6)
        ax.axvline(.5,color=GREY,lw=1.3,ls="--")
    fig.text(.066,.108,"左图比较相同的首次在线预算。右图每轮均包含 10 或 20 个示范回报，在线部分相应为 290 或 280 个块，轮间继承学习状态。",color=SOFT,fontsize=9.4)
    fig.text(.066,.051,"每格对应一个训练种子。7B 使用相同的示范集，随机组按各自种子采集，均采用动作后状态。",color=SOFT,fontsize=9.4)
    save(fig,"seeds",BASE)


def readout():
    df=pd.read_csv(DATA/"readout.csv")
    init=pd.read_csv(ROOT/"results/step5_gpu251/features/core/probe_means.csv")
    baseline=init[(init.phase=="untrained")&(init.layer==2)].r2_swing_steps.item()
    first=df[df.checkpoint.isin(["offline","b10","b50","b100","b200"])]
    late=df[df.checkpoint=="r5_end"]
    fig,(a,b)=plt.subplots(1,2,figsize=(13,6.1),width_ratios=[1.13,1])
    fig.subplots_adjust(left=.081,right=.96,top=.688,bottom=.276,wspace=.24)
    title(fig,"隐藏层读出和五轮末的到顶表现",
          "第二隐藏层预测按固定策略到顶的剩余步数   /   右图每个标记为一个种子训练出的模型，使用同一批 64 个起点")
    a.axhline(baseline,color=GREY,lw=1.35,ls="--")
    starts=pd.read_csv(DATA/"by_seed.csv")[["arm","seed","final_success"]]
    final=late.merge(starts,on=["arm","seed"],validate="1:1")
    assert len(final)==30
    for arm,label,c,marker in zip(ORDER,LABELS,[BLUE,TEAL,ORANGE,"#ad5576",PURPLE,GREY],["o","s","^","d","v","P"]):
        z=first[first.arm.eq(arm)].groupby("block").r2_swing_steps.mean().sort_index()
        a.plot(z.index,z,marker=marker,ms=4.8,color=c,lw=1.75,label=label)
        subset=final[final.arm==arm]
        b.scatter(subset.r2_swing_steps,subset.final_success,marker=marker,edgecolor=c,
                  facecolor="none",s=39,lw=1.55,zorder=4)
    a.set(title="前 200 个在线块 · 五种子均值",xlabel="在线训练块",ylabel="测试集 R²",
          xlim=(-4,205),xticks=[0,50,100,150,200])
    b.set(title="第五轮末 · 30 个模型",xlabel="测试集 R²",ylabel="到顶次数",
          ylim=(-4,68),yticks=[0,16,32,48,64])
    for ax in (a,b):
        style(ax)
    fig.legend(*a.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.52,.059),
               ncol=3,fontsize=9.4,columnspacing=2.1,handlelength=2.4)
    fig.text(.066,.029,"左图虚线为未训练网络。右图的起点数不代表独立样本量，同一位置的标记可能重叠。读出指标的高低不能单独判定策略能否到顶。",color=SOFT,fontsize=9.2)
    save(fig,"readout",BASE)


if __name__=="__main__":
    seeds()
    readout()
