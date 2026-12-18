"""Typeset the six-page synthesis from audited experiment exports (no training)."""
import argparse
from pathlib import Path
from reportlab.lib.utils import ImageReader

from build_mountaincar_report import (Report,L,R,H,TEAL,INK,BODY,SOFT,WASH,PALE)
from mechanism_results import (ROOT,BASE,PDF,Study,check,one,f,d,wins,hits,pairrange)


class Book(Report):
    def __init__(self,path,study):
        super().__init__(path)
        self.s=study
        self.c.setTitle("MountainCar 上的 LORO 复现与改进")
        self.c.setSubject("示范质量、行为克隆、运动轨迹与 Adam 状态对照")
        self.c.setCreator("建模仿真导论课程项目")
        self.c.setViewerPreference("DisplayDocTitle","true")

    def picture(self,top,stem):
        pic=ImageReader(str(self.s.fig/(stem+".png")))
        w,h=pic.getSize()
        height=(R-L)*h/w
        self.c.drawImage(pic,L,H-top-height,width=R-L,height=height,mask="auto")
        return top+height

    def page(self,i,name,title,deck,source):
        self.c.bookmarkPage(f"p{i}")
        self.c.addOutlineEntry(f"{i:02}   {name}",f"p{i}",level=0,closed=False)
        self.label(L,34,"建模仿真导论    /    MountainCar    /    复现与改进",9.1,True,TEAL)
        self.label(R,34,f"{i:02}    /    {name}",9.1,True,SOFT,"right")
        self.line(47)
        self.label(L,85,title,21.5,True,INK)
        self.para(111,deck,2,11.1,18.5)
        self.line(790)
        self.label(L,807,source,8.2,False,SOFT,bound=R-L-50)
        self.label(R,807,f"{i:02}  /  06",9,True,TEAL,"right")

    def end(self):
        self.c.showPage()


def main_result(p):
    s=p.s
    p.page(1,"结论","怎样让小车更快学会爬坡？",
           "原版 LORO 的早期优势未稳定复现。用作者 32B 示范先做行为克隆，再接在线 DDQN，十个学生都在第 10 至 19 块达标。换用同一批示范做原版预训练，十个学生全程停在 -200。",
           "2026 年 12 月 18 日    /    主对照见 comparison/groups.csv，等总步数见 archive32/budgets/groups.csv")
    p.picture(148,"matched")
    p.section(400,"32B 示范的两批结果","每组十个训练种子，每个时点复测 640 局")
    table=[]
    for arm,label in [("R","原版 DDQN"),("RD","加动作监督"),("RBC","行为克隆")]:
        r=s.old(arm,"combined")
        span="无" if not int(r["n170"]) else f'{r["hit_min"]} 至 {r["hit_max"]}'
        table.append([label,f(r["first50"]),f(r["avg"]),span,r["fixed10"]+"/640",r["fixedend"]+"/640"])
    p.table(414,["离线目标","前 50 块","全 270 块","首次达标块","第 10 块到顶","末块到顶"],
            [107,73,74,84,92,79],table,high=(2,),row=24.5)
    p.para(535,"两个均值列只计算在线回报。每块训练 200 步，再贪心评估一局，每步 -1 分。达标指最近十块的平均回报至少为 -170。固定起点到顶数按环境终止标志统计，包含第 200 步恰好到顶。",3)
    p.section(603,"计入示范采集成本，起步仍然更快")
    p.para(626,"首批五个克隆模型计入 3,000 步示范后，用 5,000 至 6,800 步首次达标。从零在线训练的五个模型中只有一个达标，用了 40,200 步。这里比较环境交互量，未计大模型推理或复测时间。",3)
    text=("保留完整的克隆模型，进入在线阶段后仅用原版 DDQN。训练中会出现回落，应在固定起点复测。"
          "这些结果说明学生更快学会控制，尚不足以证明隐藏层单独迁移有效。")
    if not s.preview:
        text=("只清空优化器 Adam 的历史后，十个模型仍全部达标，前 50 块平均回报变化为 "+d(s.delta["avg"])+
              " 分。建议保留克隆得到的完整网络。这一改进加快了控制学习，尚不能证明隐藏层能单独迁移。")
    p.note(708,text,2)
    p.end()


def history(p):
    p.page(2,"原版复现","作者的五轮平均包含不同长度的训练历史",
           "图上显示十个示范回报和 290 个在线回报。作者的 LORO 每轮实际训练 5,990 个在线块，未显示的 5,700 块仍会改变模型。后四轮从上一轮结束的模型继续。",
           "依据    /    原复现实验总报告，第 1 至 4 节    /    step5_gpu251/author_audit 与 analysis/boundaries")
    p.section(168,"同一计分窗口，首次训练和沿用旧模型差距很大","每轮 300 点累计回报")
    p.table(183,["方法与实际训练长度","第一轮","后四轮均值","五轮均值"],[215,83,104,101],[
        ["作者缓存，每轮 5,990 块","-60,000","-41,816.50","-45,453.20"],
        ["本地种子 42069，每轮 5,990 块","-60,000","-41,587.50","-45,270.00"],
        ["同一离线模型，每轮 290 块","-60,000","-55,464.75","-56,371.80"],
        ["本地五种子，每轮 290 块","-60,000","-58,963.55","-59,170.84"]],row=24.3,high=(1,2))
    p.para(327,"在第一轮结束时分叉，固定环境、空回放池和随机状态。继承完整学习状态的一支在第二轮首块已取得 -123 分，重载离线模型的一支为 -200。首块尚未更新网络。五个长段分叉中，继承组的第二轮累计回报平均高 20,489.4 分。",3)
    p.section(406,"只看没有先前在线历史的第一轮","各五个训练种子")
    p.table(421,["数据来源","前 290 块均值","千块内达标","后 3,490 块均值","末模型到顶"],
            [104,98,88,115,94],[
            ["LLM 示范","-200.00","1/5","-130.76","320/320"],
            ["随机动作","-194.40","1/5","-163.66","192/320"],
            ["在线策略","-199.18","2/5","-151.94","256/320"]],high=(0,),row=24)
    p.para(541,"统一预训练量和目标网络同步间隔后，LLM 组前 290 块回报最低，后期控制最好。长段累计回报相对随机组的优势有 90.8% 来自两个种子。原版实验支持后期表现改善，对早期提速的证据很弱。",3)
    p.section(613,"LORO-mix 为什么也会变化")
    p.para(636,"mix 把示范放进回放池，从随机网络开始，不做离线更新。将目标网络同步间隔从 1,000 次更新改成 200 次，千块内达标从 0/5 变为 4/5。但末模型只在 206/320 局到顶。比较数据来源时，训练设置也需要对齐。",3)
    p.note(710,"本地复现了连续五轮的结构和计分现象。无法找回作者整个进程当时的随机状态。后面的改进实验都从没有在线历史的第一轮开始，排除示范前缀。",2)
    p.end()


def teacher(p):
    s=p.s
    p.page(3,"示范与损失","哪些示范有用，学生又怎样利用它们？",
           "7B、32B 是生成示范的教师。公开缓存保存的是轨迹，学生是本地小网络。两份存档均取相同 30 个起点，每局前 100 步，沿用作者的动作后状态配对，离线更新 3,000 次。",
           "依据    /    teacher_prefix/summary.csv、comparison/groups.csv、archive32/analysis 及公开评分对照")
    p.section(168,"只换一种因素，观察前 50 块与全程","首批五个相同种子，回报越高越好")
    table=[]
    for name,suf in [("原版 DDQN",""),("加动作监督","D"),("行为克隆","BC")]:
        x=s.old("M7"+suf)
        y=s.old("R"+suf)
        table.append([name,f(x["first50"]),f(y["first50"]),f(x["avg"]),f(y["avg"])])
    p.table(183,["离线目标","7B 前 50 块","32B 前 50 块","7B 全程","32B 全程"],
            [116,100,106,91,92],table,row=25,high=(2,))
    p.para(306,"行为克隆直接用示范动作做分类训练。前 50 块相对原版的增益在 7B 上为 0.62 分，在 32B 上为 51.00 分，相差 50.38 分。两侧都清空 Adam 后仍相差 48.97 分。动作监督保留原损失，再鼓励示范动作得分更高。在线阶段两种模仿损失都停用。",3)
    p.section(383,"教师的区别能从左滑时的选择看出来")
    p.para(406,"作者 7B 在左滑时只有 71/1,148 次左推，32B 有 1,187/1,642 次，占比分别为 6.2% 和 72.3%。本地 7B 只加蓄力提示，学生全程均值从 -200.00 变为 -199.90，五个种子都未达标。",3)
    p.section(476,"示范即使全部成功，学生也可能学不会","独立的成功示范对照，各五个种子")
    aux=[]
    for a,k in [("JSdemo","原版 DDQN"),("JSD","加动作监督"),("JSBC","行为克隆")]:
        row=s.old(a)
        aux.append([k,row["fixed0"]+"/320",row["fixed10"]+"/320",f(row["avg"]),row["fixedend"]+"/320"])
    p.table(490,["离线目标","离线结束到顶","第 10 块到顶","全 290 块","末块到顶"],
            [112,111,106,85,87],aux,row=23.8,high=(1,2))
    p.para(609,"用公开 JevRL 评分在环境副本试算动作，教师 30/30 到顶。仅取前十局共 1,372 步作示范，原版学生仍全程为 -200。这里额外利用了动力学信息，未调用付费的 Jev Choice 接口。",3)
    p.note(696,"两份公开缓存的生成设置可能不同，不能把差距归因于参数量。32B 存档每局只记录 100 步，也不能由此推断教师在 200 步内的到顶率。",2)
    p.end()


def movement(p):
    p.page(4,"逐步重放","借坡加速需要在合适的时候改变施力方向",
           "取首个训练种子和首个固定起点。离线结束时，小车始终向左推，在谷底附近反复摆动。第 10 块的模型先向右借坡，再向左冲上坡面，最后转为右推，滑行到顶。",
           "依据    /    mechanism/tracks/keep/RBC_42069    /    对应回放页的第一组默认轨迹")
    p.picture(144,"example")
    p.section(459,"施力和滑动可以朝不同方向","第 10 块模型，按已完成的步数划分")
    p.table(473,["时间段","施力情况","实际发生的运动"],[108,115,280],[
        ["第 1 至 32 步","滑行、右推、滑行","爬上右坡，右移速度在滑行时逐渐降低"],
        ["第 33 至 91 步","持续左推","第 34 步转向左，第 74 步触及左边界"],
        ["第 92 至 117 步","持续右推","从左坡加速下滑，穿过谷底冲上右坡"],
        ["第 118 至 125 步","滑行","越过位置 0.50，环境判定到顶"]],row=24.5,high=(1,2))
    p.para(618,"连续左推的离线模型整局最大速度绝对值约为 0.0072。第 10 块的模型达到 0.0560。小车在第 74 步已经抵达左边界，接下来一段时间仍向左施力。换向时机需要结合速度和位置理解。",3)
    p.note(698,"同一起点在第 5 块仍然失败，尽管此时首批模型合计已到顶 258/320。这个例子按种子编号选择。判断方法是否有效，需要结合下一页的全部固定起点。",2)
    p.end()


def mechanics(p):
    s=p.s
    p.page(5,"总体行为","只向一个方向推，仍然可能在谷底来回滑",
           "离线结束时，32B 克隆组有 270/320 局在前 100 步连续执行同一个左推或右推动作。第 5 块时已有 263 局双向施力，258 局到顶。7B 克隆组第 10 块仍有 312 局一直左推，没有一局到顶。",
           "依据    /    mechanism/fixed/groups.csv、transitions.csv 及 direction/groups.csv    /    首批五个训练种子")
    p.picture(142,"behavior")
    p.section(475,"起步改善之后，控制仍会退步")
    p.para(498,"首批 32B 行为克隆在第 10 块到顶 266 局，第 50 块只有 182 局。配对到同一个模型和同一个起点，有 121 局丢失成功，另有 37 局新到顶。同期，前 100 步补足的平均能量差从 83.2% 降到 32.5%。双向施力只是线索，离线时的 50 局双向施力全都失败。",3)
    p.section(578,"能读出速度，学生会用它选动作吗？")
    text=("未训练网络和离线克隆网络的隐藏层都可以线性读出滑动方向，平衡准确率超过 99.9%。同一组状态上的线性预测好坏，并不能单独解释在线控制的变化。")
    if not s.preview:
        a,b=(s.mirror(0,a=k)["both_along"] for k in ("M7BC","RBC"))
        u,v=(s.mirror(10,a=k)["both_along"] for k in ("M7BC","RBC"))
        text=("固定 5,028 个测试状态的位置和速度大小，只翻转速度方向。离线结束时，7B 和 32B 克隆模型对两个方向都顺势施力的占比分别为 "+f(a,1)+"% 和 "+f(b,1)+"%。第 10 块分别为 "+f(u,1)+"% 和 "+f(v,1)+"%。翻转后的状态未必在真实轨迹中出现。这项补充检验只描述动作对速度的响应。")
    p.para(601,text,4)
    p.note(703,"原有线性读出中，连未训练网络的滑动方向平衡准确率也超过 99.9%。学生在真实轨迹中选择合适动作的能力，与隐藏层能否读出运动方向，需要分别验证。",2)
    p.end()


def optimizer(p):
    s=p.s
    rb=s.ra
    r=s.delta
    p.page(6,"优化器消融","清空 Adam 后，起步优势还在吗？",
           "每对从同一离线模型开始，保留当前网络、目标网络和全局更新计数，只清空 Adam 的一阶矩、二阶矩及参数步数。沿用旧曲线作参照，全部 45 对都只新增一次在线训练。",
           "依据    /    mechanism/online/effects.csv、fixed/groups.csv    /    计划、原始数据与复核命令见同目录")
    p.picture(145,"adam")
    p.section(393,"32B 行为克隆的前 50 块平均回报","预先指定的主比较")
    body=[]
    for batch,name in [("first","首批五对"),("confirm","复核五对"),("all","合计十对")]:
        t=s.effect(batch)
        body.append([name,f(s.score("keep",batch=batch)["first50"]),f(s.score("reset",batch=batch)["first50"]),
                     d(t["avg"],3),wins(t),pairrange(t)])
    p.table(407,["训练种子","继承","清空","配对差","正/平/负","逐一剔除后的均差"],[86,69,69,75,71,130],
            body,high=(2,),row=24.3,size=9.25)
    p.para(527,"清空后十个种子都在第 "+hits(rb)+" 块首次达标。全程均值为 "+f(rb["avg"])+"，完整继承为 "+f(s.ka["avg"])+"。前 50 块各对差值从 -18.76 到 +11.36 分。清空后仍能快速达标，现有样本不足以证明两种设置等效。",3)
    p.section(590,"单个时点的变化没有稳定复现")
    p.para(612,"第 5 块，清空 Adam 让首批到顶数从 258 升到 320，复核批次却从 219 降到 101，分母都是 320。复核批次另测 320 个起点，第 10 块从 1,088/1,600 升至 1,494/1,600，第 50 块只多到顶 13 局。",3)
    p.section(681,"旧换头实验同时改变了多个因素","只比较首批五对")
    p.note(695,"第 10 块，完整继承、只清空 Adam、换头组合依次到顶 266、"+
           s.trial(10,"reset",batch="first")["success"]+"、64 局，每组 320 局。换头组的成功全来自一个种子。换头时还同步了目标网络，无法把差距完全归于输出头。当前建议保留完整的克隆网络，在线用原始奖励继续训练。",3)
    p.end()


def build(preview):
    check(PDF.parent==ROOT.parent/"output/pdf","pdf path")
    dest=ROOT.parent/"tmp/pdfs/mechanism/preview.pdf" if preview else PDF
    s=Study(preview)
    tmp=dest.with_suffix(".building.pdf")
    p=Book(tmp,s)
    for method in [main_result,history,teacher,movement,mechanics]+([] if preview else [optimizer]):
        method(p)
    p.finish()
    tmp.replace(dest)
    print(dest)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--preview",action="store_true",help="proof the sections using the already measured reference data")
    build(cli.parse_args().preview)
