"""Build the print version from the completed GPU experiment archive.

Requires ReportLab and Microsoft YaHei (regular and bold). No model loading.
"""
from __future__ import annotations

import csv
import os
import json
import re
from pathlib import Path
from statistics import mean

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/"output/pdf/MountainCar复现实验总报告.pdf"
S4=ROOT/"results/comparisons/step4_gpu251_5seed"
S5,S6,S7=[ROOT/f"results/step{s}_gpu251" for s in (5,6,7)]
DATA=S5/"analysis"
W,H=A4
L=44
R=W-L
INK="#163049"
BODY="#233F55"
TEAL="#006C64"
OCHRE="#AD531D"
BLUE="#1769A3"
SOFT="#4E6677"
RULE="#CBD9DE"
WASH="#EAF5F2"
PALE="#F0F4F6"
SEEDS=list(range(42069,42074))
REG,BOLD="YaHei","YaHei-Bold"
for name,file in [(REG,"msyh.ttc"),(BOLD,"msyhbd.ttc")]:
    pdfmetrics.registerFont(TTFont(name,str(Path(os.environ["WINDIR"])/"Fonts"/file),subfontIndex=0))


def read(p):
    with p.open(encoding="utf-8-sig",newline="") as source:
        return list(csv.DictReader(source))


def one(rows,**keys):
    selected=[r for r in rows if all(r[k]==str(v) for k,v in keys.items())]
    if len(selected)!=1:
        raise ValueError((keys,len(selected)))
    return selected[0]


def fmt(x,n=0,sign=False):
    return format(float(x),("+" if sign else "")+",."+str(n)+"f")


def rate(x,n):
    return f"{int(float(x))}/{n:,}"


def width(s,size,bold):
    return pdfmetrics.stringWidth(s,BOLD if bold else REG,size)


class Report:
    def __init__(self,path):
        path.parent.mkdir(parents=True,exist_ok=True)
        self.c=canvas.Canvas(str(path),pagesize=A4,pageCompression=1)
        self.c.setCreator("MountainCar 复现实验 / ReportLab")
        self.c.setTitle("MountainCar 复现实验总报告 | LORO 能更快学会爬坡吗？")
        self.c.setAuthor("建模仿真导论课程项目")
        self.c.setSubject("五方法 GPU 消融、训练历史、预训练特征与独立种子确认")
        self.used=set()

    def label(self,x,y,s,size=10.5,bold=False,color=BODY,align="left",bound=None):
        s=str(s)
        w=width(s,size,bold)
        if bound and w>bound+.01:
            raise ValueError(("text too wide",s,w,bound))
        start=x-({"left":0,"right":w,"center":w/2}[align])
        if start<L-1 or start+w>R+1:
            raise ValueError(("page margins",s,start,start+w))
        self.c.setFont(BOLD if bold else REG,size)
        self.c.setFillColor(HexColor(color))
        self.c.drawString(start,H-y,s)
        self.used.update(s)

    def line(self,y,x=L,end=R,color=RULE,thickness=.6):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(thickness)
        self.c.line(x,H-y,end,H-y)

    def box(self,x,t,w,h,color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x,H-t-h,w,h,stroke=0,fill=1)

    def para(self,t,words,rows=3,size=10.6,leading=18.2,color=BODY,x=L,right=R):
        tokens=re.findall(r"[+\-]?[A-Za-z0-9][A-Za-z0-9,._:/+%\-]*|.",words)
        lines=[]
        text=""
        for word in tokens:
            candidate=text+word
            if text and width(candidate,size,False)>right-x:
                if word in "，。；、）？！》：“”个次分" and len(text)>1:
                    moved=text[-1]
                    text=text[:-1]
                    word=moved+word
                lines.append(text.rstrip())
                text=word.lstrip()
            else:
                text=candidate
        if text:
            lines.append(text.rstrip())
        if len(lines)>rows:
            raise ValueError(("too many lines",t,len(lines),lines))
        for i,s in enumerate(lines):
            self.label(x,t+i*leading,s,size,color=color,bound=right-x)
        return t+leading*(len(lines)-1)

    def page(self,i,name,title,deck,source):
        self.c.bookmarkPage(f"p{i}")
        self.c.addOutlineEntry(f"{i:02}   {name}",f"p{i}",level=0,closed=False)
        self.label(L,34,"建模仿真导论    /    MountainCar 复现实验",9.1,True,TEAL)
        self.label(R,34,f"{i:02}    /    {name}",9.1,True,SOFT,"right")
        self.line(47)
        self.label(L,85,title,22,True,INK)
        self.para(111,deck,2,11.1,18.5)
        self.line(790)
        self.label(L,807,source,8.35,False,SOFT,bound=R-L-50)
        self.label(R,807,f"{i:02}  /  06",9,True,TEAL,"right")

    def section(self,y,title,right=""):
        self.label(L,y,title,13.3,True,INK)
        if right:
            self.label(R,y,right,9.2,False,SOFT,"right",R-L-width(title,13.3,True)-12)

    def note(self,t,words,rows=2):
        self.box(L,t,2.8,17.7*rows+10,TEAL)
        self.para(t+17,words,rows,10.4,17.7,BODY,L+13,R-5)

    def table(self,t,headers,widths,body,high=(),row=25,size=9.65):
        widths=[w*float(R-L)/sum(widths) for w in widths]
        for i,cells in enumerate([headers,*body]):
            assert len(cells)==len(widths)
            y=t+row*i
            if i==0 or i-1 in high:
                self.box(L,y,R-L,row,PALE if i==0 else WASH)
            else:
                self.line(y)
            x=L
            for k,(w,value) in enumerate(zip(widths,cells)):
                pos=x+w-7 if k else x+7
                is_focus=i-1 in high
                self.label(pos,y+row*.5+size*.34,value,size if i else min(size,9.15),
                           i==0 or (is_focus and k==0),
                           INK if i==0 else TEAL if is_focus else BODY,
                           "right" if k else "left",w-12)
                x+=w
        self.line(t+(len(body)+1)*row)

    def marker(self,x,t,j,color,r=3):
        self.c.setFillColor(HexColor(color))
        if j==0:
            self.c.circle(x,H-t,r,stroke=0,fill=1)
        elif j==1:
            self.box(x-r,t-r,r*2,r*2,color)
        else:
            p=self.c.beginPath()
            p.moveTo(x,H-t+r*1.24)
            p.lineTo(x-r*1.18,H-t-r)
            p.lineTo(x+r*1.18,H-t-r)
            p.close()
            self.c.drawPath(p,stroke=0,fill=1)

    def trend(self,t,b,xlabels,ticks,series):
        x0=L+52
        x1=R-25
        xs=[x0+(x1-x0)*j/(len(xlabels)-1) for j in range(len(xlabels))]
        def yt(value):
            return b-(b-t)*(value-ticks[0])/(ticks[-1]-ticks[0])
        for v in ticks:
            self.line(yt(v),x0-4,x1+5)
            self.label(x0-10,yt(v)+3.2,fmt(v),9,False,SOFT,"right")
        for x,label in zip(xs,xlabels):
            self.label(x,b+17,label,9.25,False,SOFT,"center")
        space=(R-L)/len(series)
        for i,(name,col,ys) in enumerate(series):
            assert len(ys)==len(xs) and min(ys)>=ticks[0] and max(ys)<=ticks[-1]
            self.c.setStrokeColor(HexColor(col))
            self.c.setLineWidth(1.5)
            self.c.setDash([4,3] if i==0 else [])
            for j in range(len(xs)-1):
                self.c.line(xs[j],H-yt(ys[j]),xs[j+1],H-yt(ys[j+1]))
            self.c.setDash([])
            for x,y in zip(xs,ys):
                self.marker(x,yt(y),i,col,3.65-.45*i)
            x=L+space*i+8
            self.marker(x,t-21,i,col)
            self.label(x+10,t-17.5,name,9.4,False,BODY,bound=space-21)

    def finish(self):
        for font in (REG,BOLD):
            chars=pdfmetrics.getFont(font).face.charWidths
            missing=[v for v in self.used if ord(v) not in chars]
            if missing:
                raise ValueError((font,missing))
        self.c.save()


def history(d):
    d.page(1,"训练历史","LORO 能更快学会爬坡吗？",
           "五个独立首段结束时，LORO 均能从 64 个固定起点全部到顶。早期表现却没有稳定领先。作者图中的后四轮沿用了此前长段的训练成果，抬高了五轮平均曲线的起点。",
           "2026.12.14     /     依据 [1] 作者缓存、[2] 本地边界配对与短轮")
    rows=read(DATA/"boundaries/llm_vs_published.csv")
    short=read(DATA/"short/windows.csv")
    curves=[[float(one(rows,segment=k)[name]) for k in range(1,6)] for name in ["author","local"]]
    curves.append([float(one(short,arm="llm",seed=42069,segment=k,mode="main")["score"]) for k in range(1,6)])
    assert [round(mean(z),1) for z in curves]==[-45453.2,-45270.0,-56371.8]
    d.section(169,"同样显示 300 点，五个窗口从哪里开始？","每个窗口的累计回报，越高越好")
    d.trend(222,370,[f"第 {k} 轮" for k in range(1,6)],[-60000,-54000,-48000,-42000,-36000],
            [("作者缓存  /  长段",SOFT,curves[0]),("本地 GPU  /  长段",BLUE,curves[1]),
             ("本地 GPU  /  实际短轮",TEAL,curves[2])])
    d.table(407,["训练历史","首轮","后四轮均值","五轮均值"],[174,95,115,114],
            [[name,fmt(y[0]),fmt(mean(y[1:]),2),fmt(mean(y),1)] for name,y in zip(
                ["作者每段 5,990 块","本地每段 5,990 块","本地每轮 290 块"],curves)],(1,),23.5)
    d.para(525,"LORO 用 Qwen-7B 的前十局示范预训练 DDQN 3,000 步。每轮显示 10 个示范回报和 290 个在线回报。长段在窗口结束后还训练 5,700 块，下一轮继承上段末模型。本地两条曲线共用 42069 的离线模型，在线种子分别为 42069 和 52069。",3,10.15,17)
    d.section(600,"同一边界分叉，保留过去的学习状态能多得多少分？")
    d.table(615,["上段训练量","继承均分","重载均分","配对差 ± 样本标准差","胜 / 平 / 负"],[97,85,85,156,80],
            [["290 块","-59,831.2","-58,910.2","-921.0 ± 2,522.4","2 / 2 / 1"],
             ["5,990 块","-39,509.4","-59,998.8","+20,489.4 ± 2,636.7","5 / 0 / 0"]],(1,),24)
    d.note(710,"在长段结束后的第一次评估，继承组平均 -123，重载离线模型组为 -200。此时两边都还没有更新参数。这个差异已经存在于上段留下的模型中。",2)
    d.c.showPage()


def budgets(d):
    d.page(2,"长短预算","长程回报领先，优势出现在后段",
           "分开看完整首段与真正的短轮。每个在线块含 200 次训练环境交互和一次贪心评估。达标指最近十个在线块的平均回报首次达到 -170。",
           "依据 [2] 七组短轮、[3] 五种方法首段与分段学习速度")
    full=read(S4/"condition_summary.csv")
    arm_names=["LLM","Random","On-policy pretrain","Online","LORO-mix"]
    label=["LORO","随机数据预训练","在线策略数据预训练","纯在线 DDQN","LORO-mix"]
    results=[]
    for k,name in zip(arm_names,label):
        r=one(full,condition=k)
        results.append([name,fmt(r["return_mean"],1),fmt(r["return_sd"],1),rate(r["reached_170"],5),
                        fmt(r["last500"],2),rate(r["successes"],320)])
    d.section(165,"独立首段，每个种子训练 5,990 块","五种方法各 5 个种子")
    d.table(181,["方法","累计均分","样本标准差","曾达标","末 500 块","末模型到顶"],
            [121,94,85,57,68,81],results,(0,),23)
    d.para(342,"累计回报统一截在第 5,990 块。旧纯在线和 mix 的 42069 末模型来自第 6,000 块。LORO 末模型全部到顶，累计回报在 3/5 个种子上高于随机组，在 4/5 个种子上高于在线策略数据组。",3,10.05,16.7)
    d.section(404,"只改变预训练数据来源","各时段的平均单次回报")
    iv=read(DATA/"speed/intervals.csv")
    rows=[[name,*[fmt(one(iv,arm=a,end=last)["reward"],2) for last in (290,1000,2500,5990)]]
          for a,name in zip(["llm","random","policy"],["LLM","随机数据","在线策略数据"])]
    d.table(418,["数据来源","1-290","291-1,000","1,001-2,500","2,501-5,990"],
            [117,89,98,101,102],rows,(0,),22)
    gap=one(read(DATA/"speed/attainment_summary.csv"),candidate="llm",control="random",threshold=-170)
    pct=float(gap["only_candidate_contribution"])*100/float(gap["mean_delta"])
    d.para(524,f"到第 2,500 块，LORO 累计仍落后随机组 816.4 分。全长领先的 114,000 分中，{pct:.1f}% 来自随机组未达标的两个种子。其余三对，随机先达标两次。后 3,490 块中，十块均值达标占比为 LORO 98.8%、随机 51.0%。",3,9.8,15.4)
    d.section(582,"真正只给每轮 300 点","先在种子内平均五轮，再汇总")
    short=read(DATA/"short/summary.csv")
    values=[]
    for k,name in [("llm","LORO"),("online","纯在线"),("mix","mix"),("random","随机数据预训练"),
                   ("policy","在线策略数据预训练")]:
        r=one(short,arm=k)
        values.append([name,fmt(r["mean"],2),fmt(r["sd"],2),rate(r["floor_rounds"],25),rate(r["fixed_successes"],1600)])
    d.table(595,["方法","五轮均分","样本标准差","得分触底的轮次","轮末到顶合计"],
            [129,90,86,106,95],values,(0,),21.3,9.35)
    d.para(744,"LORO 比纯在线高 340.96 分，只有 2/5 个种子领先。LORO 和另两种受控预训练组连续更新，纯在线与 mix 每轮新建模型。另两组按作者采集结构运行的结果见数据索引 [2]。",2,9.8,16.5)
    d.c.showPage()


def features(d):
    d.page(3,"表征与控制","能读出特征，策略就能用好吗？",
           "把信息可读性和控制能力分开检验。先在固定网络上预测剩余到顶步数，再移植编码器，比较相同训练条件下的实际爬坡表现。",
           "依据 [4] 第二隐藏层读出、部件移植、固定起点评估与 Q 值复核")
    d.section(169,"离线模型的第二隐藏层","测试集 R²，越高越好")
    means=read(S5/"features/transfer/summary.csv")
    checks=[("online200","随机初始化"),("tune_llm","LLM 示范"),("tune_random","随机数据"),("tune_policy","在线策略数据")]
    for j,(a,name) in enumerate(checks):
        y=206+j*26
        v=float(one(means,arm=a,block=0)["mean"])
        d.label(L,y,name,10.2)
        d.box(L+101,y-9,330,9,PALE)
        d.box(L+101,y-9,330*v,9,[SOFT,TEAL,BLUE,OCHRE][j])
        d.label(R,y,fmt(v,3),10.5,True,INK,"right")
    d.para(313,"固定策略沿当前速度方向施力。探针用独立的整局轨迹拟合与测试。五个种子中，LLM 的读出都高于另外两种预训练来源，也都低于未经训练的网络。三种离线模型在 960 次固定起点评估中均未到顶。",3,10.3,17.8)
    d.section(391,"只更换编码器，全部参数允许更新","前 1,000 个在线块")
    ctrl=read(DATA/"controls/summary.csv")
    body=[]
    for a,name in checks:
        v=one(ctrl,arm=a,horizon=1000)
        q=one(means,arm=a,block=1000)
        body.append([name,fmt(v["avg_reward"],2)+" ± "+fmt(v["sd_reward"],2),
                     rate(v["reached_170"],5),rate(v["total_success"],320),fmt(q["mean"],3)])
    d.table(408,["编码器来源","平均回报 ± 样本标准差","曾达标","第 1,000 块到顶","此时 R²"],
            [112,144,68,107,76],body,(1,),26)
    d.para(562,"同一训练种子使用相同的新线性决策头、全新 Adam、空回放池和同步的目标网络。另做冻结编码器的对照，20 组都未达到 -170。所有冻结组都接近回报下限，难以用它们区分表征好坏。",3,10.4,18)
    d.note(616,"允许全网微调时，LLM 相对从头训练提高 18.95 分。相比随机数据编码器只高 0.63 ± 13.94 分。预训练能带来迁移收益，LLM 的额外优势很小。")
    d.section(697,"Q 值不能替代真实回报")
    d.para(721,"在种子 42069 上，LORO 第五个长段末仍有 64/64 次到顶，平均起点 Q 预测却约为正 8.27 亿。每步奖励恒为 -1，预测明显高估。另有模型在起点 Q 为负时同样能全部到顶。因此用环境回报和固定起点检验控制效果。",3,10.1,17.1)
    d.c.showPage()


def grid(d,t,labels,values,top,digits,screen=False):
    """Five ordered columns of independent training seeds."""
    x=L+155
    col=(R-x)/len(SEEDS)
    d.box(L,t,R-L,24,PALE)
    d.label(L+7,t+16,"条件",9.25,True,INK)
    for j,seed in enumerate(SEEDS):
        d.label(x+col*(j+.5),t+16,str(seed),9.25,True,OCHRE if screen and not j else INK,"center")
    for i,(name,row) in enumerate(zip(labels,values)):
        y=t+24+i*25
        d.label(L+7,y+16,name,9.65,i==0,TEAL if i==0 else BODY,bound=142)
        d.line(y+25,L,x-2)
        for j,val in enumerate(row):
            assert 0<=val<=top
            strength=(val/top)**.62
            tint="#"+"".join(f"{round(p+(q-p)*strength):02x}" for p,q in zip((241,246,246),(0,94,86)))
            d.box(x+j*col+1,y+1,col-2,23,tint)
            d.label(x+col*(j+.5),y+16,fmt(val,digits if val else 0),9.4,False,
                    "#FFFFFF" if strength>.6 else INK,"center",col-5)
    if screen:
        d.box(x+col-.8,t,1.6,24+25*len(values),OCHRE)


def mix(d):
    d.page(4,"回放池消融","mix 的起步和后期表现为何不同？",
           "LORO-mix 把 2,000 条示范直接放入回放池。它和纯在线组从相同的随机网络开始，均不做离线更新。同步间隔表示每隔多少次梯度更新复制一次目标网络。",
           "依据 [5] 同步间隔、回放池来源、动作顺序和示范保留时间")
    controls=read(DATA/"controls/interval_only/summary.csv")
    arms=[("online1000","纯在线"),("online200","纯在线"),("mix1000","mix"),("mix200","mix"),
          ("llm","完整 LORO")]
    body=[]
    for k,label in arms:
        start=one(controls,arm=k,horizon=1000)
        end=one(controls,arm=k,horizon=5990)
        body.append([label,fmt(start["interval"]),fmt(start["avg_reward"],2),rate(start["reached_170"],5),
                     fmt(end["avg_sum"],1),rate(end["total_success"],320)])
    d.section(163,"只缩短同步间隔，mix 起步改善","达标仍按最近十块均值达到 -170")
    d.table(179,["方法","同步间隔","前千块均值","千块内达标","全段累计均分","末模型到顶"],
            [87,71,86,80,103,80],body,(3,),21.9,9.4)
    d.para(331,"同为间隔 200，五个种子中有四个是 mix 比 LORO 更早达标。mix 的到顶数从第 1,000 块的 267/320 降至末模型的 206/320。后 3,490 块中，十块均值达标占比为 mix 60.2%、LORO 98.8%。",3,10.0,16.4)
    d.section(400,"改变预填充内容，固定同步间隔为 200","第 1,000 块，每格 64 个固定起点的到顶次数")
    fifo=read(DATA/"fifo/summary.csv")
    by_seed=read(DATA/"mix_actions/by_seed.csv")
    keys=["mix200","mix_permuted","mix_right","mix_random","mix_policy","online200"]
    labels=["Qwen 原顺序","每局内置乱","始终向右","随机数据","在线策略数据","空池纯在线"]
    cells=[[int(one(by_seed,arm=k,seed=s,horizon=1000)["fixed64"]) for s in SEEDS] for k in keys]
    assert all(sum(row)==int(one(fifo,arm=k)["fixed1000"]) for row,k in zip(cells,keys))
    grid(d,415,labels,cells,64,0)
    d.para(613,"Qwen 示范的 2,000 步中有 1,853 步向右。前三组从相同的十个起点出发，示范均未到顶。局内置乱保留了每种动作的次数，也改变了访问到的状态。五个训练种子共用一次置乱。原示范最晚在第 503 块末全部退出回放池，原顺序组最早在第 622 块达标。",3,10.15,17.3)
    paired=read(DATA/"mix_actions/paired_summary.csv")
    diffs=[one(paired,candidate="mix200",control=k,horizon=1000) for k in keys[1:3]]
    diff1,diff2=[fmt(r["mean"],2,True) for r in diffs]
    early=[int(one(fifo,arm=k)["fixed500"]) for k in keys[:3]]
    assert early==[26,37,64] and [sum(row) for row in cells[:3]]==[267,135,128]
    assert all(int(r["wins"])==3 and int(r["losses"])==2 for r in diffs)
    d.note(681,f"第 500 块时，前三组分别到顶 26、37、64 次，原顺序组最少。第 1,000 块时分别为 267、135、128 次，原顺序组最多。按前千块平均回报，原顺序与置乱、始终向右的差值分别为 {diff1} 和 {diff2} 分，两项比较均为 3 胜 2 负。",3)
    d.c.showPage()


def confirmation(d):
    d.page(5,"独立种子确认","二十局、1,000 步的起步优势能重复吗？",
           "在 14 个筛选条件中，只有 7B 二十局、1,000 步在首轮前 270 块就取得改善。42069 用于筛选。其余四个种子的首轮得分全部为 -60,000。",
           "依据 [6] 步骤 6 初筛、[7] 六个条件的逐种子结果和相同预算固定起点")
    data=read(S7/"analysis/by_seed.csv")
    pair=read(S7/"analysis/paired_summary.csv")
    early=read(S7/"analysis/early_fixed_summary.csv")
    arms=["7b_20_1000","7b_10_1000","7b_20_3000","7b_10_3000","random_20_1000","random_10_1000"]
    labels=["7B · 20 局 · 1,000 步","7B · 10 局 · 1,000 步","7B · 20 局 · 3,000 步",
            "7B · 10 局 · 3,000 步","随机 · 20 局 · 1,000 步","随机 · 10 局 · 1,000 步"]
    matrix=[[round(float(one(data,arm=arm,seed=s)["score"])+60000,2) for s in SEEDS] for arm in arms]
    assert int(one(early,arm=arms[0],block=270,subset="new")["successes"])==0
    assert int(one(early,arm=arms[0],block=270,subset="all")["successes"])==64
    d.section(167,"五轮均分高出下限多少？","每格为一个训练种子，基准 -60,000")
    grid(d,184,labels,matrix,max(map(max,matrix)),1,True)
    d.para(381,"竖线左侧是筛选种子。42069 在第 266 块达到 -170，第 270 块已到顶 64/64。其余四个种子在第 270 和 280 块均为 0/256。42070 到第 509 块才达标，另外三个在前 1,400 块内都未达标。",3,10.15,17)
    d.section(451,"把筛选种子单独列出","7B 二十局、1,000 步减去各对照")
    body=[]
    for ix in (1,2,4):
        r,s=[one(pair,candidate=arms[0],control=arms[ix],metric="delta",subset=t) for t in ("all","new")]
        body.append([labels[ix],fmt(r["mean"],2,True),fmt(s["mean"],2,True),
                     fmt(s["sd"],2)," / ".join(s[x] for x in ["positive","zero","negative"])])
    d.table(468,["对照","全部五个","新增四个","新增配对标准差","新增胜 / 平 / 负"],
            [143,81,85,99,98],body,(2,),25,9.55)
    d.note(593,"相对二十局随机数据，把 42069 算入后均值差为正。单看新增四个种子，7B 仅 1 胜 3 负。与二十局、3,000 步的比较也只有 1 胜 3 负，均值受 42070 影响很大。")
    d.section(680,"为什么模型规模的比较统一看前 270 块？")
    d.para(706,"每轮显示 N 个示范回报和 300 - N 个在线点。7B 每局记录 200 步，32B 每局只有 100 步，重放都未到顶。32B 的前缀每局多得 100 分。比较前 270 个在线点可以排除这部分差异。",3,10.2,17.5)
    d.c.showPage()


def archive(d):
    d.page(6,"复核与索引","实验覆盖与复用记录",
           "保留早期实验的配置与权重。步骤 4 的 25 组中，复用 14 组，新增 8 组，3 组纯在线从原检查点跨脚本版本续训。下表仅统计步骤 5 至 7 的新增运行。",
           "核对方法    /    在 loro_mountaincar 中运行 python verify_step567.py --deep")
    raw=json.loads((S7/"inventory.json").read_text(encoding="utf-8"))
    names={"boundaries":"长段与边界分叉","short":"真实短轮与重载","controls":"间隔与编码器",
           "mix_sources":"等量预填的来源","mix_actions":"局内置乱及始终向右","matrix":"14 格初筛","confirmation":"入选配置确认"}
    note=["步骤 4 的 15 个首段末恢复点","主实验 175 个窗口，另有 15 个重载",
          "包含 10 个间隔控制与 35 个编码器干预","原 mix 与空池组直接复用",
          "复放原始十个起点，重算每步状态","70 个窗口中已有 5 个",
          "150 个窗口中已有 40 个"]
    body=[[name,raw["jobs"][k],fmt(raw["blocks"][k]),msg] for (k,name),msg in zip(names.items(),note)]
    body.append(["合计",raw["total_jobs"],fmt(raw["online_blocks"]),"另有 250 个采集引导块"])
    d.table(158,["实验","目录数","在线块数","复用和范围"],[125,61,85,237],body,(7,),22.3,9.3)
    d.section(391,"结论适用范围")
    d.para(416,"硬件与时序    RTX 4090，Torch 2.5.1+cu121，NumPy 2.2.6，d3rlpy 2.6.1，Gymnasium 0.29.1。训练与策略推理使用 CUDA。作者时序 author_shift 保留动作后状态，动作前状态 standard 用于单独对照。",3,9.95,16.8)
    d.para(474,"统计单位    同一种子的五轮及每个模型的 64 个固定测试起点不能当作独立训练。五个种子共享同一份 Qwen 示范。在线块数不含离线采集和预训练成本。完整长段连续五轮仅覆盖 42069。",3,9.95,16.8)
    d.para(525,"归档核对    mix 的 42072 在首块前退出，核对零更新后原地恢复。作者完整随机状态未知。Figure 4 随机组前缀越界。12 月 3 日旧报告中的 6,000 是曲线点数，实为 3,000 次离线更新。",3,9.95,16.8)
    d.section(588,"数据索引","相对于项目内的 loro_mountaincar/results")
    records=[("作者原图与原始回报","step5_gpu251/author_audit"),
             ("窗口、重载和逐轮配对","step5_gpu251/analysis 下的 short 和 boundaries"),
             ("五方法长程矩阵","comparisons/step4_gpu251_5seed"),
             ("隐藏层与 Q 值","step5_gpu251 下的 features 和 analysis/values"),
             ("目标间隔与回放池","step5_gpu251/analysis 下的 controls、mix_actions 和 fifo"),
             ("模型、局数及更新步数","step6_gpu251/analysis"),
             ("确认与完整性清单","step7_gpu251 下的 analysis、inventory.csv、offline_models.csv")]
    for i,(title,path) in enumerate(records,1):
        y=594+i*19
        d.label(L,y,f"[{i}]   {title}",9.35,True,INK)
        d.label(L+156,y,path,9.05,False,SOFT,bound=R-L-156)
    url="https://github.com/duongnhatthang/LORO-legacy/tree/2fb45b45b832070b7da13f36ce64c07ef47f6220"
    d.label(L,760,"作者公开仓库    github.com/duongnhatthang/LORO-legacy    /    固定提交 2fb45b45",9.45,False,TEAL)
    d.c.linkURL(url,(L,H-764,R-60,H-747),relative=0,thickness=0)
    d.c.showPage()


def main():
    target=OUT.with_suffix(".tmp.pdf")
    report=Report(target)
    for page in (history,budgets,features,mix,confirmation,archive):
        page(report)
    report.finish()
    target.replace(OUT)
    print(OUT)


if __name__=="__main__":
    main()
