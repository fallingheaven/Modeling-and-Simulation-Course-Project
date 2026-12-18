"""Offline publication figures for full native online curves, independent of new training."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import matplotlib.lines as mlines
from matplotlib.ticker import FuncFormatter
from matplotlib import font_manager
import numpy as np
import pandas as pd

from improvement_data import OUT,SEEDS,complete
from prompt_pair import ensure,read,digest,save
from summarize_improvements import ANALYSIS,SHORT_NAMES

FIG=OUT/'figures'
INK='#153042'
SUB='#4C6475'
GRID='#D6E1E7'
COLOR=['#607585','#C15314','#006B65','#57539F','#A23B66']
LINE=['--','-','-',':','-.']


def theme():
    FIG.mkdir(parents=True,exist_ok=True)
    font_manager.findfont('Microsoft YaHei',fallback_to_default=False)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,
        'figure.facecolor':'white','figure.dpi':100,'savefig.dpi':155,'font.size':11,
        'text.color':INK,'axes.labelcolor':SUB,'axes.titlecolor':INK,'xtick.color':SUB,'ytick.color':SUB})


def style(ax,end,low=-203,high=-95):
    ax.set_xlim(1,end)
    ax.set_ylim(low,high)
    ax.set_xticks([1,50,100,150,200,250,end])
    ax.set_yticks([-200,-170,-140,-110])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=GRID,linewidth=.8)
    ax.axhline(-170,color=SUB,linestyle=(0,(2,3)),alpha=.65,linewidth=1)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'−{abs(x):.0f}'))


def native(groups,seeds=SEEDS):
    return {arm:np.asarray([complete(arm,s,deep=False) for s in seeds]) for arm in groups}


def legend(fig,items,y=.83,x=.055):
    handles=[mlines.Line2D([],[],color=COLOR[i],linestyle=LINE[i],linewidth=2.5,label=name)
              for i,name in enumerate(items)]
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(x,y),
               frameon=False,ncol=len(items),borderaxespad=0,fontsize=11.5,handlelength=2.8)


def smooth(x,window=10):
    return np.array([np.mean(x[max(0,i-window+1):i+1]) for i in range(len(x))])


def panel(ax,inputs,subtitle,show_y=True):
    n=len(next(iter(inputs.values()))[0])
    style(ax,n)
    ax.set_title(subtitle,loc='left',pad=16,fontweight='bold',fontsize=14)
    for i,(a,x) in enumerate(inputs.items()):
        y=smooth(x.mean(axis=0))
        ax.plot(np.arange(1,n+1),y,linestyle=LINE[i],linewidth=1.9 if i else 1.7,
                color=COLOR[i],zorder=10-i)
    ax.set_xlabel('在线训练块',labelpad=10)
    if show_y:
        ax.set_ylabel('平均回报',labelpad=12)


def comparison(name,title,subtitle,panels,groups,foot):
    fig,axes=plt.subplots(1,len(panels),figsize=(13.1,5.8),squeeze=False)
    fig.subplots_adjust(left=.079,right=.975,top=.686,bottom=.205,wspace=.25)
    fig.text(.045,.935,title,fontsize=19,fontweight='bold',va='center')
    fig.text(.046,.865,subtitle,fontsize=11.2,color=SUB)
    legend(fig,groups,y=.80,x=.043)
    for i,(caption,data) in enumerate(panels):
        panel(axes[0,i],data,caption,show_y=i==0)
    fig.text(.046,.035,foot,color=SUB,fontsize=10.5)
    fig.savefig(FIG/name)
    plt.close(fig)


def main_curves():
    asc=native(['A','D','BC'])
    arc=native(['R','RD','RBC'])
    comparison('objective.png','相同示范下，离线学习目标怎样影响在线起步？',
       '每条线先对五个训练种子取均值，再对最近十块取平均。只显示第一段在线回报，越高越好。',
       [('本地 7B  ·  10 局 × 200 步',asc),('作者的 32B  ·  30 局 × 100 步',arc)],
       ['原版 DDQN','DDQN 加动作监督','行为克隆后接 DDQN'],
       '灰色点线为 −170。每块训练 200 步，开始十块内按已有点平均。两个面板的数据来源和长度不同，方法在同一面板内比较。')
    fig,axes=plt.subplots(2,3,figsize=(13.4,7.5),sharey=True)
    fig.subplots_adjust(left=.073,right=.972,top=.763,bottom=.14,hspace=.49,wspace=.16)
    fig.text(.042,.93,'作者 32B 示范  /  五次独立训练',fontsize=19,fontweight='bold')
    fig.text(.043,.867,'相同的 30 局示范，共 3,000 条转移，唯一改动是离线损失。在线阶段均执行原版 DDQN。',color=SUB)
    for i,ax in enumerate(axes.flat):
        if not i:
            ax.axis('off')
            ax.text(.0,1.06,'前 270 块平均回报',transform=ax.transAxes,fontsize=13,fontweight='bold')
            for j,(a,x) in enumerate(arc.items()):
                y=.82-.225*j
                ax.plot([.0,.10],[y,y],color=COLOR[j],ls=LINE[j],lw=2.6,transform=ax.transAxes)
                label=['原版 DDQN','加动作监督','行为克隆'][j]
                ax.text(.143,y,label,va='center',transform=ax.transAxes,fontsize=12)
                ax.text(.95,y,'−%.2f'%abs(x.mean()),va='center',ha='right',fontweight='bold',
                        transform=ax.transAxes,color=COLOR[j],fontsize=13)
            ax.text(0,.06,'每个小图内三种方法共用同一随机种子。',color=SUB,fontsize=10,transform=ax.transAxes)
            continue
        style(ax,270,high=-83)
        ax.set_title('种子 '+str(SEEDS[i-1]),loc='left',fontsize=12,fontweight='bold',pad=10)
        ax.tick_params(labelleft=(i in (1,3)))
        ax.set_xticks([1,60,120,180,240,270])
        for j,(_,x) in enumerate(arc.items()):
            ax.plot(np.arange(1,271),smooth(x[i-1]),lw=1.5,color=COLOR[j],ls=LINE[j])
        if i>=3:
            ax.set_xlabel('在线训练块',labelpad=8)
        if i==3:
            ax.set_ylabel('平均回报',labelpad=8)
    fig.text(.043,.03,'曲线为各个种子的最近十块平均。只看纯在线评分，首次成功和阈值依据未平滑的逐块记录重新计算。',fontsize=10.5,color=SUB)
    fig.savefig(FIG/'archive_by_seed.png')
    plt.close(fig)


def forest(data,main,tag,title,subtitle):
    f=data[data.arm.isin(main)].copy()
    arm0=f.groupby('arm').size()
    ensure(all(arm0.get(k)==5 for k in main),'incomplete arm')
    ensure(f.fixedend.notna().all(),'missing fixed runs')
    y=np.arange(len(main))[::-1]
    n=len(main)
    height=2.18+n*.415
    fig=plt.figure(figsize=(12.8,height))
    top=1-1.65/height
    bottom=.58/height
    left=fig.add_axes([.215,bottom,.38,top-bottom])
    right=fig.add_axes([.71,bottom,.19,top-bottom])
    fig.text(.043,1-.4/height,title,fontsize=18,fontweight='bold')
    fig.text(.043,1-.78/height,subtitle,fontsize=10.8,color=SUB)
    fig.text(.043,1-1.28/height,'方法',fontsize=12,fontweight='bold')
    fig.text(.215,1-1.28/height,'首轮回报  ·  右侧较好',fontsize=12,fontweight='bold')
    fig.text(.71,1-1.28/height,'末块到顶  ·  共 320 次',fontsize=12,fontweight='bold')
    for ax in [left,right]:
        ax.spines[:].set_visible(False)
        ax.set_ylim(-.55,n-.45)
        ax.set_yticks([])
        ax.tick_params(length=0,pad=6)
        ax.grid(axis='x',color=GRID,alpha=.8,lw=.75)
        ax.set_axisbelow(True)
    left.set_xlim(-203,-85)
    left.set_xticks([-200,-170,-140,-110])
    left.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'−{abs(x):.0f}'))
    right.set_xlim(0,320)
    right.set_xticks([0,80,160,240,320])
    for i,a in enumerate(main):
        k=y[i]
        values=f.loc[f.arm==a].sort_values('seed')
        avg=values.avg.to_numpy()
        end=int(values.fixedend.sum())
        clr=COLOR[2] if a in ('BC','RBC','JSBC','HeadBC','R10BC','RBCstd','HeadRBC') else COLOR[1] if a in ('D','RD','JSD','HeadD','R10D','RDstd','HeadRD') else COLOR[0]
        if i%2==1:
            for ax in [left,right]:
                ax.axhspan(k-.48,k+.48,color='#F1F6F8',zorder=-3)
        left.text(-.45,k,SHORT_NAMES.get(a,a),ha='left',va='center',transform=left.get_yaxis_transform(),fontsize=11)
        left.plot([min(avg),max(avg)],[k,k],lw=1,alpha=.7,color=clr)
        left.scatter(avg,k+np.linspace(-.14,.14,5),s=18,color=clr,alpha=.6,zorder=2)
        left.scatter([avg.mean()],[k],s=45,marker='D',c=clr,edgecolors='white',lw=.8,zorder=3)
        left.text(1.025,k,f'−{abs(avg.mean()):.2f}',ha='left',va='center',
                  transform=left.get_yaxis_transform(),fontsize=10.5,fontweight='bold')
        right.barh([k],[end],height=.43,color=clr)
        right.text(1.05,k,str(end),va='center',transform=right.get_yaxis_transform(),fontsize=11,fontweight='bold')
    fig.savefig(FIG/tag)
    plt.close(fig)


def early_control(scoring=False):
    if scoring:
        folder=OUT/'jev_score/continuity'
        pair=['JSoff','JSboth']
        names=['切回原始奖励','继续用公开评分']
        title='同一批 7B 离线模型  /  在线奖励怎样影响到顶率？'
        sub='离线训练使用能量变化评分。每个柱子是五个模型在相同 64 个起点上的到顶率，数字为到顶次数，分母 320。'
        note='横轴按快照排列，间隔不等。第 1 块只收集数据，第 2 块已做 142 次在线更新。两组测试都用原环境，保持评分一致的组在第 250 块回落到零。'
        filename='score_transition.png'
        last=290
    else:
        folder=OUT/'comparison'
        pair=['RD','RBC']
        names=['加动作监督','行为克隆']
        title='32B 示范  /  固定起点到顶率随训练怎样变化？'
        sub='首批五个种子。每个学生在相同的 64 个起点上做贪心控制，柱上数字为到顶次数，合计 320 次测试。'
        note='横轴按快照排列，间隔不等。第一块只收集数据。第 2、3、5、20、150、250 块为补充读出。原版 DDQN 在共同预定时点均为 0/320。'
        filename='early_control.png'
        last=270
    snap=folder/'snapshots.csv'
    ensure(digest(snap)==read(folder/'audit.json')['files']['snapshots'],'invalid snapshots')
    d=pd.read_csv(snap)
    x=d[d.cohort.eq('initial') & d.arm.isin(pair)]
    points=[[0,1,2,3,5,10],[20,50,100,150,200,250,last]]
    goal=sum(points,[])
    data=x.pivot(index='block',columns='arm',values='reached').loc[goal]
    ensure(x.tests.eq(320).all() and len(x)==len(goal)*2,'early tests not complete')
    fig,axes=plt.subplots(1,2,figsize=(13.7,5.95),gridspec_kw={'width_ratios':[6,7]})
    fig.subplots_adjust(left=.069,right=.98,top=.68,bottom=.19,wspace=.18)
    fig.text(.042,.921,title,fontsize=19,fontweight='bold')
    fig.text(.043,.85,sub,color=SUB,fontsize=11.3)
    for i,label in enumerate(names):
        fig.text(.043+i*.195,.789,'■',fontsize=16,va='center',color=COLOR[i+1])
        fig.text(.064+i*.195,.787,label,fontsize=11.8,va='center')
    for j,(ax,ticks) in enumerate(zip(axes,points)):
        axis=np.arange(len(ticks))
        ax.set_title(['离线结束至第 10 块','第 20 块至首轮末'][j],loc='left',pad=12,fontweight='bold',fontsize=13.5)
        ax.set_xticks(axis,labels=[str(b) if b else '离线' for b in ticks])
        ax.set_xlabel('在线训练块',labelpad=9)
        ax.set_ylim(0,112)
        ax.set_xlim(-.56,len(ticks)-.44)
        ax.set_yticks([0,25,50,75,100],labels=[f'{t}%' for t in range(0,101,25)])
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color=GRID,lw=.8)
        ax.spines[:].set_visible(False)
        for i,col in enumerate(pair):
            val=data.loc[ticks,col].to_numpy()
            pos=axis+(-.204 if i==0 else .204)
            rects=ax.bar(pos,val/3.2,width=.36,color=COLOR[i+1])
            ax.bar_label(rects,labels=[str(int(m)) for m in val],padding=3,color=COLOR[i+1],
                         fontsize=9.5,fontweight='bold')
    fig.text(.043,.036,note,color=SUB,fontsize=10.2)
    if scoring:
        ensure(data.loc[250,'JSboth']==0 and data.loc[100,'JSboth']==320,'continuity footnote')
    else:
        base=d[d.cohort.eq('initial') & d.arm.eq('R')]
        ensure(len(base)==7 and base.reached.eq(0).all(),'baseline footnote')
    fig.savefig(FIG/filename)
    plt.close(fig)


def validation32():
    folder=OUT/'archive32/analysis'
    audit=read(folder/'audit.json')
    ensure(audit['deep'] and not audit['missing'],'incomplete 32B followups')
    for f in ('by_seed','online'):
        ensure(audit['files'][f]==digest(folder/(f+'.csv')),'invalid archive output')
    scores=pd.read_csv(folder/'by_seed.csv')
    curves=pd.read_csv(folder/'online.csv')
    def group(arms):
        out={}
        for arm in arms:
            rows=curves[curves.arm.eq(arm)].pivot(index='seed',columns='block',values='reward')
            ensure(rows.shape==(5,270) and not rows.isna().any().any(),'incomplete archive curve')
            out[arm]=rows.to_numpy()
        return out
    colors=['原版 DDQN','加动作监督','行为克隆']
    r=native(['R','RD','RBC'])
    comparison('archive_repeat.png','作者 32B 示范  /  换五个训练种子后能否重复？',
              '数据和参数完全相同。每个面板展示五个学生的平均回报，按最近十块平滑，开始不足十块时按已有点平均。',
              [('首批  ·  42069–42073',r),('复核  ·  42074–42078',group(r))],colors,
              '每块 200 步在线训练，点线为 −170。两批模型都从空池开始，复核检验训练随机性的影响。')
    comparison('matched.png','作者的 7B 和 32B 示范  /  相同起点与相同步数',
              '相同的 30 个起点，每局保留前 100 步。每组五个种子，3,000 次离线更新后，在线训练 270 块。',
              [('作者 7B  ·  前 100 步',group(['M7','M7D','M7BC'])),('作者 32B  ·  前 100 步',r)],colors,
              '曲线按最近十块平滑，前十块按已有点平均。示范存档的生成环境可能不同，因此不能据此单独估计模型大小的作用。')
    comparison('head32.png','32B 示范  /  保留编码器，重置输出头与优化器',
              '五个配对种子使用相同在线预算。右图各组共享对应种子的新输出头和空优化器，所有层都参与在线更新。',
              [('完整预训练模型',r),('换头后从空池训练',group(['HeadR','HeadRD','HeadRBC']))],
              ['原版编码器','动作监督编码器','行为克隆编码器'],
              '曲线为最近十块平均，开始不足十块时按已有点平均。判断特征能否迁移，应在右图内部比较。')
    main=pd.read_csv(ANALYSIS/'by_seed.csv')
    table=pd.concat([main[main.cohort.eq('initial')],scores[~scores.arm.isin(r)]],ignore_index=True)
    SHORT_NAMES.update({'RBCperm':'32B 错位克隆','RDstd':'动作前 · 加监督','Rstd':'动作前 · 原版','RBCstd':'动作前 · 克隆',
       'R10D':'前十局 · 加监督','R10':'前十局 · 原版','R10BC':'前十局 · 克隆','HeadR':'换头 · 原版',
       'HeadRD':'换头 · 加监督','HeadRBC':'换头 · 克隆'})
    forest(table,['R','RD','Rperm','RBC','RBCperm','Rstd','RDstd','RBCstd','R10','R10D','R10BC',
                  'HeadR','HeadRD','HeadRBC'],'archive_controls.png',
           '32B 机制对照  /  标签、时序、局数和输出头','圆点为一个种子的回报均值，菱形为五个种子均值。仅前十局组按 290 块统计，其余组按 270 块。右图为各自末块。')


def final():
    index=read(ANALYSIS/'manifest.json')
    ensure(index['complete'],'all tests required')
    df=pd.read_csv(ANALYSIS/'by_seed.csv')
    a=df[df.cohort.eq('initial')]
    all0=pd.read_csv(ANALYSIS/'online.csv')
    conf=all0[all0.cohort.eq('confirm')]
    def series(arms):
        return {name:conf[conf.arm==name].pivot(index='seed',columns='block',values='reward').to_numpy() for name in arms}
    comparison('validation.png','7B 原提示  /  两批训练种子',
          '两批使用完全相同的 7B 示例。每个面板五个训练种子，曲线为最近十块平均。',
          [('首批  ·  42069–42073',native(['A','D','BC'])),('复核  ·  42074–42078',series(['A','D','BC']))],
          ['原版 DDQN','加动作监督','行为克隆'],'每个种子从空回放池开始。新种子测试训练随机性的影响，两批共用同一份教师数据。')
    forest(a,['A','B','F','S','T','Z','P','D','BC'],'local.png',
        '本地 7B 的单因素实验','每个圆点代表一个种子的 290 块平均回报，菱形为五个种子的均值。右侧按相同 64 个起点评估五个末模型。')
    forest(a,['R','RD','Rperm','RBC','JSdemo','JSD','JSBC','JSeq','JSoff','JSon'],'extended.png',
        '作者示范与公开评分  /  两组独立对照','32B 组用 270 块，其余组用 290 块。圆点为单个种子，菱形为五个种子均值。评分缓存的分值与人写规则相同。')
    forest(a,['Raw','HeadA','HeadD','HeadBC','D','Dperm','BC','BCperm'],'mechanism.png',
        '换头与标签对照  /  本地 7B','前四组只比较编码器来源。后四组在相同离线目标内比较标签是否错位。圆点为单个种子，菱形为五个种子均值。')
    early_control()
    early_control(True)
    validation32()
    save(FIG/'manifest.json',dict(source=digest(ANALYSIS/'manifest.json'),code=digest(Path(__file__)),
        scoring=digest(OUT/'jev_score/continuity/audit.json'),
        archive=digest(OUT/'archive32/analysis/audit.json'),comparison=digest(OUT/'comparison/audit.json'),
        files={p.name:digest(p) for p in FIG.glob('*.png')}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--first',action='store_true')
    p.add_argument('--early',action='store_true')
    p.add_argument('--scoring',action='store_true')
    a=p.parse_args()
    theme()
    if a.early or a.scoring:
        early_control(a.scoring)
    else:
        main_curves()
        if not a.first:
            final()
