"""Plot validated segment, short-budget and matched transfer results."""
import argparse

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from plot_step5 import (BASE, BLUE, DATA, GREY, GRID, INK, NAMES, ORANGE, OUT, PURPLE,
                        S6, SEEDS, SOFT, SOURCES, TEAL, plt, save, style, title)


def histories():
    first = pd.read_csv(BASE / "author_audit/paper_rounds.csv").query("condition=='llm'")
    full = pd.read_csv(DATA / "boundaries/long_windows_42069.csv")
    main = full[full.arm=="llm"][[str(i) for i in range(1,6)]].to_numpy().ravel()
    short = pd.read_csv(DATA / "short/windows.csv")
    short = short[(short.seed==SEEDS[0]) & (short.arm=="llm") & (short["mode"]=="main")].sort_values("segment")
    records = [pd.read_csv(DATA / name) for name in ["short/matched_290.csv","boundaries/matched_5990.csv"]]
    fig,(ax,b)=plt.subplots(1,2,figsize=(12.7,5.95),width_ratios=[1.03,1])
    fig.subplots_adjust(left=.088,right=.97,top=.67,bottom=.25,wspace=.29)
    title(fig,"同样显示 300 点，之前训练了多久？",
          "左图为 LORO 的五个连续窗口，右图为相同边界上继承学习状态与重载离线模型的配对差")
    for y,label,m,c in [(first.score.to_numpy(),"作者缓存，长段截窗","s",GREY),
                        (main,"本地长段截窗","o",BLUE),(short.score.to_numpy(),"本地实际短轮","^",TEAL)]:
        ax.plot(range(1,6),y,label=label,marker=m,color=c,lw=2,ms=5)
    ax.legend(loc="lower center",bbox_to_anchor=(.49,-.45),ncol=3,fontsize=8.7,
              handlelength=1.5,columnspacing=.9)
    ax.set(title="五轮的 300 点得分",xticks=range(1,6),xlabel="连续轮次",ylabel="累计回报",
           ylim=(-61700,max(-34000,max(main)+1700)),xlim=(.85,5.15))
    ax.yaxis.set_major_formatter("{x:,.0f}")
    for i,(df,color,name) in enumerate(zip(records,[TEAL,BLUE],["先训练 290 块","先训练 5,990 块"])):
        for j,arm in enumerate(SOURCES):
            x=j+(i-.5)*.34
            y=df[df.arm==arm].sort_values("seed").delta.to_numpy()
            assert len(y)==5
            b.bar(x,y.mean(),color=color,width=.29,label=name if j==0 else "",alpha=.82)
            b.scatter(x+np.linspace(-.1,.1,5),y,s=19,facecolor="white",edgecolor=INK,lw=.8,zorder=4)
    b.axhline(0,color=GREY,lw=.85)
    b.set_xticks(range(3),["LLM","在线策略数据","随机数据"])
    b.set(title="第 2 轮的配对提升",ylabel="继承得分减重载得分",xlabel="预训练数据来源")
    b.yaxis.set_major_formatter("{x:,.0f}")
    b.legend(loc="lower center",bbox_to_anchor=(.5,-.45),ncol=2,fontsize=9)
    for a in [ax,b]:
        style(a)
    fig.text(.066,.027,"本地长段在线种子 42069，短轮 52069。两者共用同一离线模型。右图柱高为五种子均值，圆点为配对差。长短两种历史使用不同的在线随机流。",fontsize=9.2,color=SOFT)
    save(fig,"histories")


def transfer():
    df = pd.read_csv(DATA / "controls/by_seed.csv")
    df = df[df.horizon == 1000]
    fig,axs = plt.subplots(1,2,figsize=(12.7,5.8),sharey=True)
    fig.subplots_adjust(left=.113,right=.951,top=.68,bottom=.25,wspace=.17)
    title(fig,"只换编码器，在线前 1,000 块能否更快改善？",
          "同种子采用相同随机决策头、全新 Adam、空回放池与 200 步目标网络更新间隔   /   圆点为种子，竖线为五种子均值")
    sources = ["untrained",*SOURCES]
    arms = [[f"freeze_{s}" for s in sources],["online200",*[f"tune_{s}" for s in SOURCES]]]
    all_rows = df[df.arm.isin(arms[0]+arms[1])]
    xmin = min(-199.9, all_rows["mean"].min())
    xmax = max(-185, all_rows["mean"].max()+4)
    for ax,items,name in zip(axs,arms,["冻结编码器，只更新线性头","允许全部参数更新"]):
        for j,(src,arm) in enumerate(zip(sources,items)):
            sub = df[df.arm==arm].sort_values("seed")
            scores = sub["mean"].to_numpy()
            assert len(scores) == 5
            ax.hlines(j,xmin,xmax,color=GRID,lw=1)
            ax.scatter(scores,j+np.linspace(-.2,.2,5),color="white",edgecolor=[BLUE,ORANGE,TEAL,PURPLE,GREY],
                       zorder=3,s=30,lw=1.35)
            ax.vlines(scores.mean(),j-.29,j+.29,color=INK,lw=2.1,zorder=4)
            ax.text(1.01,j,f"{scores.mean():.1f}",ha="left",va="center",fontsize=9.5,
                    transform=ax.get_yaxis_transform())
        ax.set_yticks(range(4),["未训练","LLM","在线策略数据","随机数据"])
        ax.set(title=name,xlabel="在线平均回报",ylim=(3.55,-.55),xlim=(xmin-2.5,xmax))
        style(ax,"x")
    legend = [plt.Line2D([],[],marker="o",ls="none",mfc="white",mec=color,label=str(seed))
              for seed,color in zip(SEEDS,[BLUE,ORANGE,TEAL,PURPLE,GREY])]
    fig.legend(handles=legend,ncol=5,loc="lower center",bbox_to_anchor=(.5,.073))
    fig.text(.066,.04,"完全重合的回报用纵向错位区分。未训练且允许全部更新的条件直接复用目标网络间隔 200 的纯在线实验。",fontsize=9.5,color=SOFT)
    save(fig,"transfer")


def heat(fig,ax,values,labels,cols,name,top,fmt=",.1f",palette=None):
    pal=LinearSegmentedColormap.from_list("effort",palette or ["#f2f4f6","#c6e0ec","#67adcb","#115982"])
    ax.imshow(values,vmin=0,vmax=top,cmap=pal,aspect="auto")
    ax.set_xticks(range(len(cols)),cols)
    ax.set_yticks(range(len(labels)),labels)
    ax.set_title(name,fontsize=11.5)
    ax.xaxis.tick_top()
    for (i,j),v in np.ndenumerate(values):
        c = "white" if v>top*.8 else INK
        displayed = format(v,fmt) if v else "0"
        if v>0 and float(displayed.replace(",",""))==0:
            displayed="<"+format(.1**int(fmt[-2]),fmt)
        ax.text(j,i,displayed,ha="center",va="center",color=c,fontsize=9.4)
    for y in np.arange(.5,len(labels),1):
        ax.axhline(y,color="white",lw=2)
    for x in np.arange(.5,len(cols),1):
        ax.axvline(x,color="white",lw=2)
    style(ax,None)


def interval():
    root=DATA/"controls/interval_only"
    tab=pd.read_csv(root/"by_seed.csv")
    first=tab[tab.horizon.eq(5990)]
    mix=tab[tab.arm.eq("mix200")].pivot(index="seed",columns="horizon",values="fixed64")
    fig,(a,b)=plt.subplots(1,2,figsize=(12.9,6.15),width_ratios=[1.12,1])
    fig.subplots_adjust(left=.081,right=.96,top=.685,bottom=.275,wspace=.31)
    title(fig,"mix 更早达标，之后还能保持吗？",
          "左图记录最近 10 块平均回报首次达到 -170 的时间   /   右图单独复测 mix 目标更新间隔 200 的各个快照")
    lines=[("mix200","mix · 200",TEAL,"-"),("mix1000","mix · 1,000",TEAL,"--"),
           ("llm","LORO · 200",BLUE,"-"),("online200","纯在线 · 200",ORANGE,"-"),
           ("online1000","纯在线 · 1,000",ORANGE,"--")]
    for arm,label,color,ls in lines:
        z=first[first.arm.eq(arm)]["first_10avg_ge_-170"].dropna().sort_values().to_numpy()
        a.step(np.r_[0,z,5990],np.r_[0,np.arange(1,len(z)+1),len(z)],where="post",
               color=color,ls=ls,label=label,lw=2.1,alpha=.9)
        a.scatter(z,np.arange(1,len(z)+1),s=21,color=color,zorder=4)
    a.set(title="曾达标的训练种子数",xlabel="在线训练块",ylabel="种子数",xlim=(-50,6040),
          ylim=(-.15,5.35),yticks=range(6),xticks=[0,1000,2000,3000,4000,5000,5990])
    a.xaxis.set_major_formatter("{x:,.0f}")
    style(a)
    heat(fig,b,mix.loc[SEEDS].to_numpy(),[str(s) for s in SEEDS],["290","1,000","2,500","5,990"],
         "mix · 每次 64 个固定起点的到顶数",64,",.0f")
    b.set_xlabel("保存模型时的在线块数")
    b.set_ylabel("训练种子")
    fig.legend(*a.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.51,.068),
               ncol=5,fontsize=9.4,columnspacing=1.6,handlelength=2.4)
    fig.text(.066,.034,"图例数字为目标网络更新间隔。首次通过阈值后左图计数不再减少。固定起点单独评测，当前策略的能力可能随训练下降。",fontsize=9.4,color=SOFT)
    save(fig,"interval")


def matrix():
    a = pd.read_csv(S6 / "analysis/matched_cache.csv")
    keys=[(size,n) for size in ["7b","32b"] for n in (10,20,30)]
    order = [(size,n,step) for size,n in keys for step in (1000,3000)]
    table = a.set_index(["size","episodes","steps"]).loc[order]
    labels = [f"{s.upper()}   {n} 局" for s,n in keys]
    fig,axs = plt.subplots(1,3,figsize=(12.7,6.45),sharey=True)
    fig.subplots_adjust(left=.123,right=.97,top=.687,bottom=.21,wspace=.18)
    title(fig,"去掉示范前缀，统一看每轮前 270 个在线点",
          "各格为总回报相对 -54,000 的增量   /   零表示 270 个点的评估回报均为 -200   /   数值越高越好")
    fields=["common270_mean_cache","common270_mean_local","first270_local"]
    top=max((table[fields]+54000).max().max(),1)
    for ax,col,label in zip(axs,fields,["作者缓存 · 五行均值","本地短轮 · 五轮均值","本地短轮 · 首轮"]):
        values=table[col].to_numpy().reshape(-1,2)+54000
        heat(fig,ax,values,labels,["1,000 步","3,000 步"],label,top)
        ax.axhline(2.5,color="white",lw=6)
    fig.text(.066,.111,"前两图的五个窗口共用各自模型。作者每段训练 6,000 减示范局数个在线块，本地每轮只训练 300 减示范局数个在线块。",fontsize=9.4,color=SOFT)
    fig.text(.066,.053,"本地仅一个离线种子和一个在线种子。7B 示范每局 200 步，32B 每局 100 步。相同局数仍有数据量差异，等长对照另列。",fontsize=9.4,color=SOFT)
    save(fig,"matrix",S6)


def dynamics():
    path = BASE / "features"
    y = "r2_swing_steps"
    original = pd.read_csv(path / "core/probe_means.csv")
    original = original[original.layer.eq(2)]
    early = pd.read_csv(path / "early/probe_means.csv")
    early = early[early.layer.eq(2)&early.segment.eq(1)]
    tune = pd.read_csv(path / "transfer/summary.csv")
    tune = tune[tune.block.le(290)]
    start = original[original.phase.eq("untrained")][y].item()
    fig,(a,b)=plt.subplots(1,2,figsize=(12.7,6.1),sharey=True)
    fig.subplots_adjust(left=.085,right=.968,top=.68,bottom=.267,wspace=.12)
    title(fig,"开始在线训练后，到顶步数更容易从隐藏层读出吗？",
          "第二隐藏层   /   同一组独立测试轨迹   /   每个标记是五个种子的平均 R²   /   第 0 块为尚未在线更新的快照")
    for ax in (a,b):
        style(ax)
        ax.axhline(start,color=GREY,ls="--",lw=1.35,label="未训练网络，固定参考")
        ax.set(xlabel="在线训练块",xlim=(-6,296),xticks=[0,50,100,150,200,250,290])
    for arm,c,marker in zip(SOURCES,[BLUE,ORANGE,PURPLE],["o","s","^"]):
        z=early[early.arm.eq(arm)].sort_values("block")
        initial=original[(original.arm==arm)&original.phase.eq("offline")&original.pretrain_step.eq(3000)][y].item()
        a.plot(np.r_[0,z.block],np.r_[initial,z[y]],marker=marker,color=c,lw=1.85,ms=5,label=NAMES[arm])
        z=tune[tune.arm.eq("tune_"+arm)].sort_values("block")
        b.plot(z.block,z["mean"],marker=marker,color=c,lw=1.85,ms=5,label=NAMES[arm])
    online=tune[tune.arm=="online200"].sort_values("block")
    b.plot(online.block,online["mean"],marker="D",color=TEAL,lw=1.8,ms=4.5,label="从头在线训练")
    a.set(title="从离线学习状态继续",ylabel="测试集 R²")
    b.set_title("只移植编码器，重新初始化决策头")
    b.margins(y=.12)
    handles,labels=b.get_legend_handles_labels()
    order=[1,2,3,4,0]
    fig.legend([handles[j] for j in order],[labels[j] for j in order],loc="lower center",
        bbox_to_anchor=(.52,.077),ncol=5,fontsize=9.3,handlelength=1.8,columnspacing=1.7)
    fig.text(.066,.04,"左图在线种子 52069–52073，右图 42069–42073。右图各组共用同种子的新 Q 头、空回放池和全新 Adam。仅在各图内部比较。",fontsize=9.4,color=SOFT)
    save(fig,"dynamics")


def sources():
    d=pd.read_csv(DATA/"mix_actions/by_seed.csv")
    d=d[d.horizon.eq(1000)]
    order=["mix200","mix_permuted","mix_right","mix_random","mix_policy","online200"]
    names=["Qwen 原顺序","每局内置乱","始终向右","随机数据","在线策略数据","空池纯在线"]
    score=d.pivot(index="arm",columns="seed",values="mean").loc[order,SEEDS].to_numpy()+200
    fixed=d.pivot(index="arm",columns="seed",values="fixed64").loc[order,SEEDS].to_numpy()
    assert np.isfinite(score).all() and np.isfinite(fixed).all() and (score>=0).all()
    fig,(a,b)=plt.subplots(1,2,figsize=(12.7,6.65))
    fig.subplots_adjust(left=.172,right=.958,top=.689,bottom=.2,wspace=.095)
    title(fig,"回放池里放什么，能帮助 mix 更早学会爬坡？",
          "同列为相同的训练种子   /   随机初始化网络，目标间隔 200，无离线更新   /   前五组各预填 2,000 条转移")
    heat(fig,a,score,names,[str(s) for s in SEEDS],"前 1,000 块的平均回报相对 -200 的增量",
         max(score.max(),1),",.2f")
    heat(fig,b,fixed,[""]*len(names),[str(s) for s in SEEDS],"第 1,000 块末的到顶次数（共 64 次）",
         64,",.0f",["#f2f4f6","#c7e6dc","#5eb7a4","#076655"])
    for ax in (a,b):
        ax.axhline(2.5,color="white",lw=5)
        ax.axhline(4.5,color="white",lw=5)
    fig.text(.066,.103,"前三组共用十个示范起点，均按动作重新演算状态。置乱仅保持每局各动作的次数。空池纯在线第一块未更新参数。",fontsize=9.6,color=SOFT)
    fig.text(.066,.049,"每个格子对应一个种子。右图重复使用 64 个固定评估起点，颜色深浅分别按左右两图各自的刻度比较。",fontsize=9.6,color=SOFT)
    save(fig,"mix_sources")


def rounds():
    d = pd.read_csv(DATA / "short/windows.csv")
    d = d[d["mode"].eq("main")]
    order=["llm","policy","random","online","mix","split","retain"]
    labels=["LLM · 继承","在线策略数据 · 继承","随机数据 · 继承","纯在线 · 新建",
            "mix · 新建","先在线再预训练 · 新建","随机留池 · 新建"]
    counts=d.groupby("arm").seed.nunique()
    table=d.pivot_table(index="arm",columns="segment",values="score",aggfunc="mean").loc[order]+60000
    fig,ax=plt.subplots(figsize=(12.7,6.6))
    fig.subplots_adjust(left=.235,right=.96,top=.684,bottom=.19)
    title(fig,"每轮只给 300 个显示点，离开长训练历史后还有多少提升？",
          "分数相对 -60,000 的增量   /   每格在相同轮次按种子取均值   /   有前缀的组每轮训练 290 个在线块，纯在线为 300 块")
    label=[f"{label}   ({counts[arm]})" for label,arm in zip(labels,order)]
    heat(fig,ax,table.to_numpy(),label,[f"第 {i} 轮" for i in range(1,6)],"短程五轮",max(1,table.to_numpy().max()))
    ax.axhline(2.5,lw=6,color="white")
    fig.text(.066,.099,"括号内为独立种子数。上三行每轮重建回放池，保留整套学习状态。下四行按脚本结构每轮新建模型，在线目标更新间隔也不同。",fontsize=9.4,color=SOFT)
    fig.text(.066,.043,"同一种子的五轮有连续的随机历史。每一列的改善不能外推为五个独立新模型的平均冷启动表现。",fontsize=9.4,color=SOFT)
    save(fig,"short")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("figure",choices=["histories","transfer","matrix","rounds","dynamics","interval","sources","all"])
    key=p.parse_args().figure
    for fn in [histories,transfer,matrix,rounds,dynamics,interval,sources]:
        if key in (fn.__name__,"all"):
            fn()
