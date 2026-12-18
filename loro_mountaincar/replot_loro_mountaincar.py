"""Redraw the MountainCar panels from numeric release caches in the project env.

The author plot convention (population std / sqrt(5)) is used purely for
matching the released display. It is not an independent-seed confidence band.
"""
import numpy as np
import pandas as pd

from audit_step5_cache import OUTPUT as MAIN
from audit_step6_cache import OUT as MATRIX
from experiment_state import atomic_csv
from plot_step5 import BLUE, ORANGE, PURPLE, TEAL, GREY, SOFT, plt, style, save
from matplotlib.lines import Line2D


def smooth_rbf(values, smooth=10.):
    # One-dimensional, equally spaced x. Legacy scipy.interpolate.Rbf,
    # multiquadric basis and default epsilon, evaluated at its original knots.
    n = len(values)
    x = np.arange(n, dtype=float)
    eps = (x[-1]-x[0])/n
    r = np.abs(x[:,None]-x[None,:])/eps
    k = np.sqrt(1+r*r)
    return k @ np.linalg.solve(k-smooth*np.eye(n),values)


def data():
    t = pd.read_csv(MAIN / "paper_points.csv")
    main = {k:z.pivot(index="round",columns="point",values="reward").to_numpy()
            for k,z in t.groupby("condition")}
    table = pd.read_csv(MATRIX / "points.csv")
    raw = {k:z.pivot(index="segment",columns="point",values="reward").to_numpy()
           for k,z in table.groupby(["size","episodes","steps"])}
    np.testing.assert_array_equal(raw["7b",10,3000], main["llm"])
    assert len(raw) == 12 and len(main) == 5
    raw["online"] = main["online"]
    return main,raw


def style_plot(ax):
    style(ax)
    ax.set(xlim=(0,300),xticks=[0,50,100,150,200,250,300],ylim=(-210,-50),
           yticks=[-200,-170,-140,-110,-80,-50])


def series(ax, values, label, color, processed=None):
    y = values.mean(0) if processed is None else processed
    margin = values.std(0,ddof=0)/np.sqrt(5)
    x = np.arange(300)
    ax.fill_between(x,y-margin,y+margin,color=color,alpha=.14,edgecolor="none")
    ax.plot(x,y,lw=1.2,color=color,label=label)


def figures34(main):
    fig,axs = plt.subplots(1,2,figsize=(12.7,5.8),sharey=True)
    fig.subplots_adjust(left=.08,right=.965,bottom=.245,top=.675,wspace=.12)
    fig.text(.065,.92,"发布缓存复算    /    Figure 3、4",weight="bold",fontsize=18)
    fig.text(.065,.837,"每个位置取五行均值   /   图例按原 notebook 的逐点求和与整数截断   /   回报越高越好",color=SOFT)
    labels = dict(llm="LORO",online="纯在线",mix="LORO-mix",random="随机数据",policy="在线策略数据")
    colors = dict(llm=BLUE,online=TEAL,mix=GREY,random=PURPLE,policy=ORANGE)
    for ax,keys,title in zip(axs,[["online","llm","mix"],["online","llm","policy","random"]],
                             ["Figure 3   预训练与混入经验","Figure 4   离线数据来源"]):
        for name in keys:
            y = main[name]
            series(ax,y,f"{labels[name]}   {int(sum(y.mean(0))):,}",colors[name])
        style_plot(ax)
        ax.set_title(title)
        ax.set_xlabel("显示点（从 0 计）")
        ax.legend(loc="upper right",fontsize=9,ncol=2,columnspacing=.9,handlelength=1.3)
    axs[0].set_ylabel("回报")
    fig.text(.065,.1,"随机组前 10 项均低于纵轴下限，保留原记录。LORO 的后四行含此前在线训练，纯在线及 mix 每行重建模型。",fontsize=10,color=SOFT)
    fig.text(.065,.045,"阴影沿用原图的五行总体标准差除以 √5。连续行共享学习状态，阴影不能当作五个独立种子的置信区间。",fontsize=9.5,color=SOFT)
    save(fig,"figure3-4",MAIN)


def figures_ablations(raw):
    names = list(raw)
    curves = smooth_rbf(np.column_stack([raw[k].mean(0) for k in names]))
    smoothed = dict(zip(names,curves.T))
    output = []
    for k in names:
        size,n,steps = ("online",0,0) if k=="online" else k
        output.append(pd.DataFrame(dict(size=size,episodes=n,steps=steps,point=np.arange(1,301),
                         mean=raw[k].mean(0), smooth=smoothed[k], band=raw[k].std(0)/np.sqrt(5))))
    atomic_csv(MATRIX / "plot_data.csv",pd.concat(output,ignore_index=True))
    for number,title in [(10,"模型规模"),(16,"预训练更新步数"),(22,"示范局数")]:
        cols = 2 if number==22 else 3
        fig,axes = plt.subplots(2,cols,figsize=(12.7,7.6),sharex=True,sharey=True)
        fig.subplots_adjust(left=.078,right=.965,bottom=.19,top=.785,hspace=.37,wspace=.14)
        fig.text(.064,.933,f"发布缓存复算    /    Figure {number}　{title}",weight="bold",fontsize=18)
        keys = {10:["7B","32B"],16:["1,000 步","3,000 步"],22:["10 局","20 局","30 局"]}[number]
        palette = [GREY,BLUE,ORANGE,PURPLE]
        for (j,i),ax in np.ndenumerate(axes):
            n = 10*(i+1)
            step = [1000,3000][j]
            size = ["7b","32b"][j]
            if number == 10:
                series_keys = [(m,n,step) for m in ["7b","32b"]]
                subtitle = f"{n} 局   /   {step:,} 步"
            elif number == 16:
                series_keys = [(size,n,t) for t in (1000,3000)]
                subtitle = f"{size.upper()}   /   {n} 局"
            else:
                step = [1000,3000][i]
                series_keys = [(size,z,step) for z in (10,20,30)]
                subtitle = f"{size.upper()}   /   {step:,} 步"
            for k,label,c in zip(["online",*series_keys],["纯在线",*keys],palette):
                series(ax,raw[k],label,c,smoothed[k])
            style_plot(ax)
            ax.set_title(subtitle,fontsize=11)
            if i==0:
                ax.set_ylabel("回报")
            if j==1:
                ax.set_xlabel("显示点（从 0 计）")
        fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=4,loc="upper left",bbox_to_anchor=(.058,.901))
        fig.text(.064,.083,"五行均值按原 notebook 的多二次径向基函数平滑，参数为 10。阴影宽度取原始五行总体标准差除以 √5，仅复现原图口径。",fontsize=9.5,color=SOFT)
        fig.text(.064,.038,"7B 记录每局 200 步，32B 每局 100 步，均未到顶。每行前缀含本组示范回报，之后仅展示该长段的开头。",fontsize=9.5,color=SOFT)
        save(fig,f"figure{number}",MATRIX)


if __name__ == "__main__":
    main,raw = data()
    figures34(main)
    figures_ablations(raw)
