"""Static, publication-sized Chinese figures made from validated local CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "results/step5_gpu251"
DATA = BASE / "analysis"
FEAT = BASE / "features"
OUT = BASE / "figures"
S6 = ROOT / "results/step6_gpu251"
BLUE, ORANGE, PURPLE, TEAL, GREY = "#1468a6","#c06514","#84579a","#087969","#576775"
INK, GRID, SOFT = "#1d3447","#e1e8ee","#506274"
SOURCES = ["llm","policy","random"]
NAMES = dict(llm="LLM 预训练",policy="在线策略数据预训练",random="随机预训练",
             untrained="未训练网络",online="纯在线 DDQN",mix="LORO-mix")
COLORS = dict(llm=BLUE,policy=ORANGE,random=PURPLE,untrained=GREY,online=TEAL,mix=GREY)
SEEDS = list(range(42069,42074))

plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],
    "axes.unicode_minus":False,"font.size":10.5,"text.color":INK,"axes.labelcolor":INK,
    "xtick.color":SOFT,"ytick.color":SOFT,"axes.titlecolor":INK,"axes.titleweight":"bold",
    "axes.labelpad":7,"axes.titlepad":13,"axes.titlesize":12,"legend.fontsize":10,
    "legend.frameon":False,"savefig.facecolor":"white","axes.axisbelow":True})


def style(ax,grid="y"):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    if grid:
        ax.grid(axis=grid,color=GRID,lw=.85)


def title(fig,label,description,x=.066):
    fig.text(x,.945,label,fontsize=18,weight="bold",va="top")
    fig.text(x,.858,description,color=SOFT,fontsize=10.5,va="top")


def save(fig,name,folder=OUT):
    folder.mkdir(exist_ok=True,parents=True)
    fig.savefig(folder / f"{name}.png",dpi=160)
    plt.close(fig)


def probe():
    a = pd.read_csv(FEAT / "core/probe_means.csv")
    a = a[a.layer == 2]
    b = pd.read_csv(FEAT / "sensitivity/summary.csv")
    y = "r2_swing_steps"
    baseline = float(a[a.phase == "untrained"][y].item())
    fig,(l,r) = plt.subplots(1,2,figsize=(12.7,5.75),width_ratios=[1.18,1])
    fig.subplots_adjust(left=.075,right=.959,top=.692,bottom=.235,wspace=.27)
    title(fig,"隐藏层能否预测沿速度方向加速时，还需要多少步到顶？",
          "第二隐藏层的线性读出   /   五个训练种子的测试集平均 R²   /   越高表示从表示中越容易读出该指标")
    l.axhline(baseline,lw=1.7,ls="--",color=GREY)
    for name,m in zip(SOURCES+["untrained"],["o","s","^","D"]):
        if name != "untrained":
            z = a[(a.phase=="offline") & (a.arm==name)].sort_values("pretrain_step")
            l.plot(np.r_[0,z.pretrain_step],np.r_[baseline,z[y]],color=COLORS[name],
                   marker=m,ms=4,lw=1.9)
        z = b[b.arm==name].sort_values("per_behavior")
        r.plot([0,2,4,5],z[y],color=COLORS[name],lw=1.9,linestyle="--" if name=="untrained" else "-",
               label=NAMES[name],marker=m,ms=5)
    l.set(title="离线学习过程",xlim=(-40,3040),ylim=(.74,.865),xlabel="DDQN 离线更新步数",ylabel="测试集 R²")
    l.set_xticks([0,600,1200,1800,2400,3000])
    r.set(title="固定离线模型，改变拟合探针的轨迹数",xlim=(-.18,5.18),ylim=(.54,.88),
          xlabel="训练探针的轨迹数（对数刻度）",ylabel="测试集 R²")
    r.set_xticks([0,2,4,5],[4,16,64,128])
    for ax in [l,r]:
        style(ax)
    fig.legend(*r.get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.055),ncol=4)
    fig.text(.066,.035,"右图用 3,000 步快照。子集结果为 8 次整局抽样的均值，验证集和测试集不变。两图纵轴范围不同。",color=SOFT,fontsize=9.5)
    save(fig,"readout")


def action_maps():
    table = pd.read_csv(FEAT / "bank.csv")
    policies = pd.read_csv(FEAT / "core/fixed_by_seed.csv")
    fig,axs = plt.subplots(2,3,figsize=(12.7,7.2),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.965,top=.755,bottom=.185,hspace=.30,wspace=.12)
    fig.text(.06,.948,"相同状态下，三个模型如何选动作？",fontsize=18,weight="bold",va="top")
    fig.text(.06,.876,"训练种子 42069   /   每格使用相同的 5,120 个独立测试状态   /   右上角为另测的 64 个固定起点到顶数",color=SOFT)
    pal = [BLUE,"#a3adb3",ORANGE]
    with np.load(FEAT / "core/greedy_actions.npz",allow_pickle=False) as cache:
        bank = table.iloc[cache["bank_id"]]
        for j,arm in enumerate(SOURCES):
            for i,(phase,seg,n) in enumerate([("offline",0,0),("long",1,5990)]):
                ax = axs[i,j]
                a = cache[f"{arm}_42069_{phase}_{seg}_{n}"]
                s = policies[(policies.arm==arm)&(policies.phase==phase)&(policies.training_seed==42069)]
                for action in [1,2,0]:
                    df = bank[a==action]
                    ax.scatter(df.position,df.velocity,color=pal[action],s=4,alpha=.71,edgecolor="none")
                style(ax,None)
                ax.axhline(0,zorder=-1,color=GRID,lw=.85)
                ax.axvline(.5,linestyle=":",color=GREY,lw=.9,zorder=-1)
                ax.set(xlim=(-1.23,.61),ylim=(-.074,.076),yticks=[-.06,-.03,0,.03,.06],
                       xticks=[-1.2,-.8,-.4,0,.5])
                ax.text(.97,.94,f"{int(s.successes.iloc[0])}/64",ha="right",va="top",
                        transform=ax.transAxes,weight="bold",bbox=dict(fc="white",ec="none",pad=2))
                if i==0:
                    ax.set_title(NAMES[arm])
                if i==1:
                    ax.set_xlabel("位置")
                if j==0:
                    ax.set_ylabel(("仅离线预训练" if i==0 else "再在线 5,990 块")+"\n速度")
    legend = [Line2D([],[],marker="o",color=c,ls="None",label=label) for c,label in zip(pal,["向左加速","滑行","向右加速"])]
    legend.append(Line2D([],[],color=GREY,ls=":",label="目标位置 0.5"))
    fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.5,.026),ncol=4)
    save(fig,"actions")


def calibration():
    raw = pd.read_csv(DATA / "values/archive_models.csv")
    rows = []
    for stage,arm in [("long",a) for a in SOURCES+["online","mix"]]+[("standard","llm"),("standard","random")]:
        rows.append(raw[(raw.stage==stage)&(raw.arm==arm)].sort_values("training_seed"))
    fig,ax=plt.subplots(figsize=(12.7,6.1))
    fig.subplots_adjust(left=.21,right=.962,top=.735,bottom=.179)
    title(fig,"能到顶的策略，可能同时严重高估回报",
          "每格为一个训练种子的末模型   /   上行为 64 个固定起点的贪心动作 Q 值中位数，下行为实际到顶次数")
    values = np.stack([z.median_q.to_numpy() for z in rows])
    from matplotlib.colors import ListedColormap
    ax.imshow((values>0).astype(int),cmap=ListedColormap(["#edf1f4","#fae6d3"]),aspect="auto",vmin=0,vmax=1)
    for i,z in enumerate(rows):
        for j,(_,s) in enumerate(z.iterrows()):
            q = s.median_q
            txt = f"{q:+,.0f}" if abs(q)>=1000 else f"{q:+.1f}"
            ax.text(j,i-.17,txt,ha="center",va="center",weight="bold",fontsize=10.8,
                    color="#914207" if q>0 else INK)
            ax.text(j,i+.205,f"{int(s.reached_goal)}/64",ha="center",va="center",fontsize=9,color=SOFT)
    ax.set_xticks(np.arange(5),SEEDS)
    ax.set_yticks(np.arange(len(rows)),[NAMES[a] for a in SOURCES+["online","mix"]]+
                  ["LLM（standard）","随机（standard）"])
    ax.xaxis.tick_top()
    for i in np.arange(.5,len(rows),1):
        ax.axhline(i,color="white",lw=5 if i==4.5 else 2)
    for j in np.arange(.5,5,1):
        ax.axvline(j,color="white",lw=2)
    style(ax,None)
    fig.text(.066,.091,"每步奖励 -1，折扣 0.99，正 Q 值超出可实现范围。橙色标出正值。底部两行使用动作前状态，其余预训练组使用动作后状态。",fontsize=9.5,color=SOFT)
    fig.text(.066,.042,"纯在线和 mix 的 42069 末模型来自第 6,000 块，其他模型来自第 5,990 块。",fontsize=9.5,color=SOFT)
    save(fig,"values")


def long_pairs():
    df = pd.read_csv(DATA / "boundaries/matched_5990.csv")
    fig,axs=plt.subplots(1,3,figsize=(12.7,5.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.079,right=.965,top=.675,bottom=.248,wspace=.12)
    title(fig,"同一训练边界，保留在线学习状态能提高多少回报？",
          "五个独立种子   /   已在线训练 5,990 块   /   每条线连接同一环境、同一初始随机状态下的两次 300 点评分")
    for ax,arm in zip(axs,SOURCES):
        d=df[df.arm==arm].sort_values("seed")
        color=COLORS[arm]
        for i,z in enumerate(d.itertuples()):
            ax.plot([z.reset,z.carry],[i,i],color=color,lw=1.8,alpha=.6)
            ax.scatter([z.reset],[i],marker="s",facecolor="white",edgecolor=GREY,s=43,zorder=3)
            ax.scatter([z.carry],[i],marker="o",color=color,s=42,zorder=4)
            if z.carry <= -59000:
                ax.text(-58400,i,"近下限",va="center",fontsize=9,color=SOFT)
        ax.set_yticks(range(5),SEEDS)
        ax.set(xlim=(-61600,-35000),ylim=(4.58,-.58),
               title=f"{NAMES[arm]}   +{d.delta.mean():,.1f}")
        ax.set_xticks([-60000,-50000,-40000])
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        style(ax,"x")
    axs[1].set_xlabel("300 点累计回报")
    legend = [Line2D([],[],marker="s",color=GREY,mfc="white",ls="None",label="重载 3,000 步离线状态"),
              Line2D([],[],marker="o",color=BLUE,ls="None",label="继承前段完整状态")]
    fig.legend(handles=legend,ncol=2,loc="lower center",bbox_to_anchor=(.5,.066))
    fig.text(.066,.034,"两支都清空回放池。每格标题为五个种子的平均配对差。接近下限时符号会重叠，精确差值见逐种子表。",fontsize=9.5,color=SOFT)
    save(fig,"carry")


def speed():
    rows = pd.read_csv(DATA / "speed/by_block.csv")
    table = pd.read_csv(DATA / "speed/intervals.csv")
    fig,(l,r) = plt.subplots(1,2,figsize=(12.7,5.6),width_ratios=[1.17,1])
    fig.subplots_adjust(left=.078,right=.965,top=.68,bottom=.25,wspace=.32)
    title(fig,"LLM 的累计领先主要出现在第 2,500 块之后",
          "步骤 4 的独立首段   /   每种数据来源各 5 个训练种子   /   统一作者状态时序、目标网络更新间隔 200")
    ref = rows[rows.arm=="llm"].mean_area.to_numpy()
    for arm in ["policy","random"]:
        z=rows[rows.arm==arm]
        l.plot(z.block,ref-z.mean_area.to_numpy(),label="LLM 减"+NAMES[arm],color=COLORS[arm],lw=2)
    l.axhline(0,lw=.9,color=GREY)
    l.axvline(2500,color=GREY,lw=1,ls=":")
    l.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    l.set(title="从第一块起累加的配对回报差",xlim=(0,5990),ylim=(-20500,122000),
          xticks=[0,1000,2500,4000,5990],xlabel="在线训练块",ylabel="平均累计回报差")
    l.legend(loc="upper left")
    mids = np.arange(4)
    for i,arm in enumerate(SOURCES):
        z=table[table.arm==arm].sort_values("start")
        x=mids+(i-1)*.245
        r.bar(x,100*z.fraction_170,width=.22,color=COLORS[arm],label=NAMES[arm])
        if i==0:
            r.text(x[-1],100*z.fraction_170.iloc[-1]+2,"98.8%",ha="center",fontsize=9,color=BLUE)
    r.set(title="各时间段内的达标比例",ylabel="10 块移动均值达到 -170 的比例（%）",
          xlabel="在线训练块范围",ylim=(0,112),yticks=[0,25,50,75,100])
    r.set_xticks(mids,["1–290","291–1,000","1,001–2,500","2,501–5,990"],fontsize=9)
    r.legend(loc="upper left",fontsize=9.5)
    for ax in [l,r]:
        style(ax)
    fig.text(.066,.092,"左图正值表示 LLM 累计回报更高。到第 2,500 块，LLM 相对随机组为 -816.4，相对在线策略数据组为 -1,854.6。",fontsize=9.5,color=SOFT)
    fig.text(.066,.04,"右图按同一条曲线计算连续移动均值，前 9 块因窗口未满记为未达标。相邻窗口互相重叠，不能按独立试验计数。",fontsize=9.5,color=SOFT)
    save(fig,"speed")


if __name__ == "__main__":
    speed()
    probe()
    action_maps()
    calibration()
    long_pairs()
