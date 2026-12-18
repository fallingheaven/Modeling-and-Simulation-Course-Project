"""Generate the readable synthesis and its quantitative appendix from checked exports."""
import argparse

from mechanism_results import (ARM,BASE,DOCS,KINDS,NAMES,PDF,TITLE,Study,check,d,f,
                               hits,pairrange,wins,digest,obj,read)

PREFIX="../loro_mountaincar/results/improvements/"
M=PREFIX+"mechanism/"


def mdtable(cols,records):
    return "\n".join(["| "+" | ".join(cols)+" |","|---|"+"---:|"*(len(cols)-1)]+
                     ["| "+" | ".join(str(x) for x in r)+" |" for r in records])


def reached(row):
    return row["success"]+"/"+row["n_trials"]


def threshold(row):
    return row["n_hit"]+"/"+row["n"]


def primary_table(s):
    body=[]
    for batch,name in NAMES.items():
        x=s.score(batch=batch)
        y=s.score("reset",batch=batch)
        e=s.effect(batch)
        body.append([name+" "+e["n"]+" 对",f(x["first50"]),f(y["first50"]),d(e["avg"],3),
                     d(e["median"],2),wins(e),pairrange(e)])
    return mdtable(["训练种子","继承","清空","平均差","差值中位数","正/平/负","逐一剔除后的平均差"],body)


def mechanism_comparison(s):
    records=[]
    for k,name in KINDS.items():
        group=s.score(k,batch="first")
        records.append([name,f(group["first10"]),f(group["first50"]),f(group["avg"]),
                        threshold(group),*[reached(s.trial(b,k,batch="first")) for b in (10,50,270)]])
    return mdtable(["首批五个模型","前 10 块","前 50 块","全段","达标","第 10 块到顶","第 50 块到顶","末块到顶"],records)


def summary(s):
    matched=[]
    for suf,label in [("","原版 DDQN"),("D","加动作监督"),("BC","行为克隆")]:
        p,q=[s.score(a=a+suf,batch="first") for a in ("M7","R")]
        matched.append([label,f(p["first50"]),f(q["first50"]),f(p["avg"]),f(q["avg"]),
                        threshold(p),threshold(q)])
    cross=s.inter()
    reset_cross=s.inter("reset")
    impact=mdtable(["离线目标","7B 前 50 块","32B 前 50 块","7B 全程","32B 全程","7B 达标","32B 达标"],matched)
    effect=s.delta
    milestones=[]
    for b in (0,2,3,5,10,20,50,100,270):
        r=s.trial(b)
        milestones.append(["离线结束" if not b else b,format(int(r["online_updates"]),","),
                           r["both"],f(r["vmax"],4),f(r["gain"],1)+"%",r["success"]])
    motion=mdtable(["训练阶段","在线更新数","双向施力局数","平均峰值速率","平均补足能量差","到顶局数"],milestones)
    mirror=[s.mirror(0,a=a) for a in ("M7BC","RBC")]
    return f"""# MountainCar 上的 LORO 复现与改进

2026 年 12 月 18 日　[六页打印版](../output/pdf/{TITLE}.pdf) · [逐步回放](MountainCar轨迹回放.html) · [全部 45 个条件]({M}全部实验索引.md) · [配对结果与细节]({M}REPORT.zh-CN.md) · [复核命令]({M}REPRODUCE.zh-CN.md)

**原版 LORO 的早期加速没有稳定复现。** 在 MountainCar 上，最可靠的正结果来自改变学生的学习方式。用作者 32B 示范先做行为克隆，再接在线双重深度 Q 学习（DDQN），十个种子全部在第 10 至 19 块首次达标。用同一份示范做原版 DDQN 预训练，十个种子的在线回报全程为 -200。

**模型离线结束时还不会爬到顶，但能在少量在线更新后学会。** 32B 行为克隆从离线结束的 0/640 提高到第 5 块的 477/640。此时已训练 1,000 个在线环境步、更新 742 次。清空优化器 Adam 的历史后，十个模型依然全部达标，前 50 块的平均回报变化为 {d(effect["avg"])} 分。建议保留克隆学到的完整网络，在线用原奖励，持续看真实环境表现。

## 1　先分清作者图中的训练历史

原图的一个 300 点窗口包含 10 个示范回报和 290 个在线回报。作者主线每段实际训练了 5,990 块。显示完 290 个在线点后，又训练 5,700 块，下一轮继续用此时的模型。后四轮在图左端已经有了此前长段的训练经验。五行均值包含不同起点，无法直接衡量从头学习的速度。

本地固定第一段结束时的环境、空回放池和随机状态。在进入第二轮时，沿用完整状态的分支首次回报为 -123，恢复为原离线状态的分支为 -200。此时尚未在线更新。只训练图中显示的短预算，首轮五个种子的 300 点累计回报均为 -60,000。

独立首段长测中，LLM 示范、随机数据和在线策略数据预训练的前 290 块平均回报为 -200.00、-194.40、-199.18。到第 5,990 块，三个末模型组分别在 320、192、256 局到顶，分母均为 320。原版 LORO 的后期控制有优势。LORO-mix 直接用示范填充回放池，目标网络同步间隔从 1,000 改成 200，前千块达标数从 0/5 变为 4/5，末模型到顶仍有回落。

[原版复现总报告](MountainCar复现实验总报告.md) · [作者流程与复现边界](作者原始流程与复现边界.md)

## 2　更好的示范需要配合合适的离线目标

7B 和 32B 都指生成示范的大模型。缓存里是轨迹。学生在本地读取轨迹训练，使用小型网络。主对照取两份作者存档中相同的 30 个起点、每局前 100 步。沿用作者的动作后状态配对 `author_shift`，即把动作和执行这个动作之后的状态配对。各组离线更新 3,000 次，随后在线 270 块。横向比较仅取共同的首批五对训练种子。

{impact}

原版 DDQN 让学生估计动作能带来多少未来回报，示范中的动作并非必须模仿的答案。行为克隆让学生直接预测示范动作。加动作监督保留原来的时序差分损失，同时要求示范动作得分高于其他动作。在线阶段一律撤掉模仿损失。行为克隆相对各自原版的前 50 块增益，7B 为 {d(cross["gain7"])}，32B 为 {d(cross["gain32"])}。**两种示范下增益相差 {f(cross["avg"])} 分，五对方向一致。** 两侧都清空 Adam 后，7B 与 32B 的增益分别为 {d(reset_cross["gain7"])} 和 {d(reset_cross["gain32"])}，差值仍有 {f(reset_cross["avg"])} 分。每个教师只有一份缓存，生成设置还可能不同。该差值不能归因于模型参数量本身。

![相同训练种子下的前 50 块与全段回报]({M}figures/matched.png)

- **提示词。** 本地 7B 加蓄力提示，左滑时左推比例从 5.9% 增至 12.2%。首批学生全程均值从 -200.00 到 -199.90，无一达标。本地 7B 加行为克隆的十种子均值为 -191.73，6/10 达标。该实验使用本地十局示范，和上表的作者等长 7B 分开统计。
- **示范质量。** 作者 7B 左滑时左推 71/1,148 次，32B 为 1,187/1,642 次。32B 每局只保存 100 步。利用 JevRL 公开评分和仿真副本另做 30 局全成功示范，取前十局训练后，原版学生仍全程 -200，克隆组均值为 -145.93。这项辅助实验用到了动力学信息，未调用官方付费接口。
- **状态和动作是否对应。** 保持每个训练批次的动作数量，循环错开模仿标签，32B 行为克隆提前到顶次数从 1,135 降至 39，分母均为 1,350。改用真实动作前状态的克隆组全段均值为 -141.73，起步优势仍在。
- **等量环境交互。** 计入 3,000 步示范，首批五个 32B 克隆模型在总预算 5,000 至 6,800 步首次达标。从零在线训练仅一个种子达标，用了 40,200 步。相同 8,000 步时两组最近十块均值分别为 -134.80 和 -200.00。此处只比较环境步数，未计推理和复测用时。

[教师与学习目标的配对增益]({M}online/interaction_by_seed.csv) · [等步数比较]({PREFIX}archive32/budgets/groups.csv) · [提示、筛选、错位标签与公开评分]({PREFIX}REPORT.zh-CN.md)

## 3　小车具体学会了什么

[打开逐步回放](MountainCar轨迹回放.html)，默认第一对训练种子 42069、固定起点 100000，无需联网。离线结束时，小车连续左推 200 步，只在谷底附近摆动。第 5 块在这一局仍然失败。第 10 块的模型先向右借坡，第 33 步开始左推，第 74 步抵达左边界。第 92 步转为右推，最后滑行 8 步，在第 125 步越过终点。

![同一起点的真实位置、速度和施力方向]({M}figures/example.png)

### 十个 32B 行为克隆模型，均沿用原 Adam

每个时点 10 个训练种子各测同样的 64 个起点，分母为 640。双向施力表示前 100 步既有左推又有右推。峰值速率和补足能量差也按前 100 步统计，提前到顶则止于该步。到顶列使用整局至多 200 步的实际终止标志。

{motion}

补足能量差指机械能的变化除以从起点到终点的势能差，逐局计算再平均。它只用于分析轨迹。双向施力不保证成功，离线结束时已有 88 局同时使用左右推力，全部失败。第 3 块的 70 局成功中，41 局在第 100 步后才首次用到另一种推力。

### 两份教师缓存，仅比较首批五对

作者 7B 行为克隆离线后，320 局的前 100 步全部连续右推。第 10 块已有 312 局改成连续左推，仍无一到顶。同期 32B 组在 271 局出现双向施力，266 局到顶。**能根据状态改变施力时机，比单纯多向左推更能解释差异。**

![相同起点下的双向施力、能量和到顶率]({M}figures/behavior.png)

优势有回落。首批 32B 行为克隆从第 10 到第 50 块，145 局保住成功，121 局由成功变失败，37 局新到顶，另有 17 局两次均失败。到第 270 块，首批恢复至 308/320。十种子合计末块，动作监督为 602/640，行为克隆为 598/640。前者的全段均值为 -151.29，后者为 -143.57。早期速度、全程表现和末模型到顶率各有侧重。

[完整固定起点汇总]({M}fixed/groups.csv) · [相同时点间的成败变化]({M}fixed/transitions.csv) · [逐局压缩表]({M}fixed/episodes.csv.gz)

## 4　优势来自优化器历史吗

**本次只清空 Adam。** 优化器会用过去的梯度调整接下来的更新。为检验这段历史的作用，每对从同一离线模型出发，保留相同的当前网络、输出头、目标网络、超参数、空回放池和在线随机起点。DDQN 全局更新计数保留在 3,000，仍每 200 次更新同步目标网络。只清空优化器的一阶矩、二阶矩和各参数步数。主指标预先定为 32B 行为克隆前 50 块平均回报，配对差按清空减继承计算。

{primary_table(s)}

![十个训练种子的前 50 块配对差]({M}figures/adam.png)

**单个时点的结论会翻转。** 在第 5 块，清空 Adam 使首批到顶数从 258/320 增至 320/320，复核批次却从 219/320 降至 101/320。合并两批，清空与继承分别为 {reached(s.trial(5,"reset"))} 和 477/640。到第 10 块，两组又变为 549/640 和 482/640。

复核批次另取 [320 个起点]({M}starts320/groups.csv)。第 10 块，清空组到顶 1,494/1,600，继承组为 1,088/1,600，五对均提高。第 50 块，两组为 863 和 850 局，只差 13 局。短期动作和成功率会受优化器状态影响，不能把某一块的提升视为稳定提速。

清空组首次达标在第 {hits(s.ra)} 块，全程均值 {f(s.ra["avg"])}，完整继承为 {f(s.ka["avg"])}。起步收益可以在清空 Adam 后出现。前 50 块个别种子的变化介于 {d(effect["low"])} 和 {d(effect["high"])} 分之间。逐一剔除范围用来检查个别种子的影响，不能当作置信区间。样本不足以证明两种设置完全等效。

### 与旧换头实验比较，只取共同的首批五对

{mechanism_comparison(s)}

旧换头组保留两层编码器，替换输出头，重置优化器，并立即把目标网络同步到新网络。第 10 块的 64 次成功全部来自 42070。单独清空 Adam 没有重现这类大幅下降。**保留整个网络更稳妥。** 旧实验同时改变了输出头与目标网络，尚不能识别输出头单独贡献了多少。

[单因素设计]({M}design.zh-CN.md) · [逐种子差值]({M}online/pairs.csv) · [换头参数核对]({M}online/head_audit.csv)

## 5　能否说更快学到了特征

把速度方向从隐藏层读出来很容易。未训练网络的滑动方向平衡准确率也超过 99.9%。用隐藏层预测按速度持续施力还需多少步到顶，未训练网络与离线 32B 克隆的测试 R² 为 0.844、0.843。早期控制明显改善，线性读出没有表现出同等优势。

观察重放后又做了一项补充检查。固定测试状态的位置和速度绝对值，分别输入左滑和右滑。在 5,028 对非零速度输入上，离线结束时，首批 7B 和 32B 克隆模型对两种速度都顺势施力的比例分别为 {f(mirror[0]["both_along"],1)}% 和 {f(mirror[1]["both_along"],1)}%。到第 10 块，这两个比例分别为 {f(s.mirror(10,a="M7BC")["both_along"],1)}% 和 {f(s.mirror(10)["both_along"],1)}%。如果只要求速度翻转时改变动作，哪怕其中一个方向选择滑行，对应比例为 {f(s.mirror(10,a="M7BC")["switch"],1)}% 和 {f(s.mirror(10)["switch"],1)}%。

这说明离线后的 32B 克隆模型已经会在部分状态下看速度方向选动作，早期在线更新又加强了这种反应。翻转后的状态不一定出现在模型自己走出的轨迹上。能在给定状态下做选择，仍不保证从静止出发就能积累足够速度。

**结论限于这套 MountainCar 实验。** 示范中包含较多可学习的换向动作，直接模仿这些动作后，学生在在线训练中更快形成有效的爬坡策略。现有数据不能证明模型越大越好，也不能把改进归为原版 LORO 已经验证的特征学习加速。

[隐藏层读出]({PREFIX}features/by_seed.csv) · [同位置反向速度查询]({M}direction/groups.csv) · [追加检查的边界]({M}direction.zh-CN.md)

## 计分与范围

- 每块训练 200 步，另做一次贪心评估。原环境每步 -1，回报越高越好。达标指最近十个在线回报的均值至少一次达到 -170。提前到顶按回报高于 -200 统计，固定起点复测则包含第 200 步恰好到顶。
- 旧 RTX 4090 环境。训练种子 42069 至 42073，复核为 42074 至 42078。在线种子均加 10,000。相同起点、重复测试和滑动窗口不会增加独立训练样本量。
- 改进阶段共 45 个条件、280 条在线曲线、78,600 个训练块，已剔除归档分支。此次新增 45 条在线曲线，全部沿用旧预训练模型，新增离线更新为零。共校验 {s.audit["unique"]} 个独立重放文件、{s.audit["unique_rollouts"]:,} 局和 {s.audit["transitions"]:,} 次状态转移。第二批另有 [320 个额外起点]({M}starts320/groups.csv) 的配对检查，未计入上述重放数。原复现长段另计。

[全部运行和原始路径]({M}inventory/runs.csv) · [数值校验清单]({M}audit.json) · [进度记录](后续实验计划.md)
"""


def appendix(s):
    primary=[]
    for seed in range(42069,42079):
        x,y=s.pair("keep",seed),s.pair("reset",seed)
        first,second=float(x["first50"]),float(y["first50"])
        primary.append([seed,f(first),f(second),d(second-first),x["rolling170"] or "未达标",
                        y["rolling170"] or "未达标",f(x["avg"]),f(y["avg"])])
    detail=mdtable(["种子","继承前 50","清空前 50","配对差","继承达标块","清空达标块","继承全段","清空全段"],primary)
    timing=[]
    for block in (0,2,3,5,10,20,50,100,200,270):
        h=[s.trial(block,k,batch=b)["success"] for b in ("first","confirm","all") for k in ("keep","reset")]
        timing.append([block,*h,int(h[-1])-int(h[-2])])
    times=mdtable(["块","首批继承","首批清空","复核继承","复核清空","合计继承","合计清空","总差值"],timing)
    objective=[]
    transfer=[]
    for a,name in ARM.items():
        batch="first" if a.startswith("M7") else "all"
        q=s.score(a=a,batch=batch)
        t=s.score("reset",a,batch)
        e=s.effect(batch,a)
        objective.append([name,e["n"],f(q["first50"]),f(t["first50"]),d(e["avg"]),wins(e),
                          d(s.effect(batch,a,"avg")["avg"]),threshold(t)])
        for k in ("keep","reset"):
            rr=s.score(k,a,batch)
            counts=[reached(s.trial(b,k,a,batch)) for b in (0,10,50,270)]
            transfer.append([name+" · "+KINDS[k],f(rr["first10"]),f(rr["last50"]),threshold(rr),*counts])
    objectives=mdtable(["离线设置","对数","继承前 50","清空前 50","均差","正/平/负","全 270 块均差","清空后达标"],objective)
    fixed=mdtable(["组别","前 10","末 50","达标","离线","第 10 块","第 50 块","末块"],transfer)
    gaps=[]
    for k in ("keep","reset"):
        for loss,tag in [("D","动作监督"),("BC","行为克隆")]:
            for metric,label in [("first50","前 50"),("avg","全段")]:
                r=s.inter(k,loss,metric)
                gaps.append([KINDS[k]+" · "+tag,label,d(r["gain7"]),d(r["gain32"]),d(r["avg"]),wins(r)])
    inter=mdtable(["处理与目标","窗口","7B 增益","32B 增益","两项增益之差","正/平/负"],gaps)
    legacy=obj(BASE/"starts320/audit.json")
    check(legacy["complete"] and legacy["additional_episodes"]==4800 and
          digest(BASE/"starts320/groups.csv")==legacy["groups"]["sha256"],"additional tests")
    extra=read(BASE/"starts320/groups.csv")
    additional=mdtable(["训练块","继承到顶","清空到顶","新到顶","丢失成功","到顶数正/平/负","回报均差"],
                        [[r["block"],r["keep"],r["reset"],r["gained"],r["lost"],wins(r),d(r["delta_score"])]
                         for r in extra])
    motion=[]
    for a in ("M7BC","RBC"):
        for b in (0,3,5,10,50,270):
            r=s.trial(b,a=a,batch="first")
            motion.append([a,b,r["only_left"],r["only_right"],r["both"],f(r["push_switch"]),
                           f(r["velocity_turn"]),f(r["left_pct"],1)+"%",f(r["right_pct"],1)+"%",
                           f(r["gain"],1)+"%",r["success"]])
    forces=mdtable(["模型","块","全左","全右","双向","施力换向","速度换向","左滑左推","右滑右推","补足能量差","到顶"],motion)
    mirror=[]
    for a in ("M7BC","RBC","R","RD"):
        for b in (0,5,10,50,270):
            r=s.mirror(b,a=a)
            p=s.mirror(b,a=a,region="start_x")
            test=s.trial(b,a=a,batch="first")
            mirror.append([a,b,*[f(r[k],1)+"%" for k in ("switch","both_along","same_left","same_right")],
                           f(p["both_along"],1)+"%",reached(test)])
    signs=mdtable(["模型","块","换动作","双向顺势","都左推","都右推","起点区双向顺势","实际到顶"],mirror)
    e=s.delta
    early,later=s.effect(metric="first10"),s.effect(metric="last50")
    ag=s.effect(metric="avg")
    t=s.audit
    common=s.trial(5)
    obs=[int(s.trial(b)["success"]) for b in (0,5,10,50,270)]
    check(obs==[0,477,482,368,598],"fixed-start narrative")
    check(common["both"]=="482" and s.trial(3)["success_without_both"]==s.trial(3)["success_late_switch"]=="41","motion narrative")
    return f"""# Adam 单因素消融与运动轨迹

[最终报告](../../../../docs/{TITLE}.md) · [交互回放](../../../../docs/MountainCar轨迹回放.html) · [设计](design.zh-CN.md) · [复核方法](REPRODUCE.zh-CN.md) · [全部条件](全部实验索引.md)

**32B 行为克隆的前 50 块平均回报，从完整继承的 {f(s.ka["first50"])} 变为仅清空 Adam 的 {f(s.ra["first50"])}。** 两批十对的平均变化为 {d(e["avg"],3)} 分，正差 {e["positive"]} 对、负差 {e["negative"]} 对。清空后十个模型均达标。用已有模型重新开始在线训练，不需要重新生成示范或重复离线预训练。

## 1　单独移除 Adam 历史

在线主网、输出头和目标网络都与对应旧权重逐项相同。保留学习率和其他超参数、目标网络间隔 200、DDQN 更新计数 3,000、初始空回放池和相同在线随机状态。仅清空 Adam 的一阶矩、二阶矩和参数步数。第 1 块不更新，第 2 块已做 142 次更新。两条分支的动作可以在更新后不同，后续实际经历也就可能不同。

{primary_table(s)}

{detail}

正差表示清空后回报更高。主指标在训练前选定。十对的前 10 块、全 270 块与末 50 块均差分别为 {d(early["avg"])}、{d(ag["avg"])}、{d(later["avg"])}。逐一剔除的范围是每次移除一对后重算均差的最小值和最大值，用于衡量个别种子对均值的影响。十个训练种子共享同一份教师示范。无法据此证明等效。

![按种子配对的前五十块回报差](figures/adam.png)

[所有曲线](online/curves.csv) · [逐种子](online/by_seed.csv) · [组均值](online/groups.csv) · [配对明细](online/pairs.csv) · [配对汇总](online/effects.csv)

### 早期单个时点与总趋势

32B 行为克隆在每个时点的到顶局数。首批和复核分别以 320 为分母，合计为 640。最后一列按清空减继承的到顶局数计算。

{times}

首批第 5 块清空组到顶 320/320，完整继承为 258/320。到第 10 块，清空组又降到 253/320，低于继承组的 266/320。复核批次在第 5 块与第 10 块的组间方向均与首批相反。固定起点结果说明更新初期的行为确实发生变化，单个时点不足以判断整体提速。重置同时移除矩估计与用于偏差修正的步数，无法区分这两项的贡献。

## 2　其他目标与匹配的教师比较

首批 7B 和 32B 各有五对种子。32B 额外有五对复核，所以下表按每个组内全部可用种子算清空效应。7B 与 32B 的直接比较在后面的表中统一取共同的五对，避免种子不对等。

{objectives}

{fixed}

固定到顶次数含刚好第 200 步到顶。前 10 块与末 50 块使用训练时每块的单局在线评估。第 1 块没有参数更新，预测沿用第 0 块。原版 32B 的继承模型 42069 缺少第 2、3、5、20 块权重。这些时点的原版固定复测只对实际保存的种子计数，未使用插值或补训。上表展示两侧均完整的时点。

### 额外 320 个起点

首批配对完成后、第二批训练前，按既有的独立起点复测方案补做检查。只取第二批 32B 行为克隆，位置种子 940000 至 940319。两侧每个时点各 1,600 局，独立单位为五对训练种子。新到顶和丢失成功均从继承侧看向清空侧，按相同模型种子及环境起点一一对齐。

{additional}

第 10 块的五对学生清空后到顶数均提高，但 42074 的平均回报反而下降 24.57 分，更多到顶不保证用步更少。第 50 块只有两对的到顶数提高。继承侧和第 0 块均沿用历史记录。只新增 4,800 局评估，与 64 个起点上的轨迹重放另计。该项检验不用于选择参数或检查点。[补充方案](starts320.zh-CN.md) · [逐种子](starts320/by_seed.csv) · [分组](starts320/groups.csv)

### 只取共同的五对训练种子

每个教师内先算模仿目标相对原版 DDQN 的增益，再用 32B 增益减去 7B 增益。相同动作监督或相同行为克隆内比较，不混用两种目标。

{inter}

[逐对增益](online/interaction_by_seed.csv) · [汇总](online/interaction.csv)

## 3　与原先的换头组合分开看

{mechanism_comparison(s)}

![首批五个学生三种起点下的轨迹](figures/handoff.png)

复核了 15 对换头前后的存档。两层隐藏层的四个参数张量全部保留，输出层权重和偏置全部改变。原模型的当前网络与目标网络有非零差异，最大参数差在 0.00630 至 0.03253 之间。既有换头实验把目标网络同步到新模型，同时把优化器和全局更新计数重置为零。原全局计数 3,000 是 200 的整数倍，同步周期位置一致。

第 10 块仅清空 Adam 的行为克隆到顶 {reached(s.trial(10,"reset",batch="first"))}，旧换头组合只有 64/320。换头还涉及目标网络的改变，清空 Adam 与换头组合的差不能全部算成输出头的独立贡献。更合理的判断是，保留完整网络能保住早期控制优势的主要部分。

[换头参数审计](online/head_audit.csv) · [复测配对差](fixed/pairs.csv) · [按种子汇总](fixed/effects.csv)

## 4　重放运动与动作

M7BC、RBC 分别是作者 7B 和 32B 的行为克隆。R 是 32B 原版，RD 是 32B 加动作监督。此表仅用首批五个训练种子，每个时点 320 局，均继承 Adam。全左、全右指前 100 步每一步都向同侧施力。双向表示这段内同时有左右推力。施力换向忽略中间的滑行，速度换向忽略零速度。两列都是平均每局次数。左滑左推与右滑右推在每个模型内按动作前的非零速度方向统计，再按训练种子等权平均。

{forces}

统计窗口止于第 100 步或提前到顶。峰值速率、最左位置、最右位置和能量差见[逐种子表](fixed/by_seed.csv)。物理诊断量为 E(x,v) = v²/2 + (0.0025/3) sin(3x)。补足能量差按每局 [E(xₜ,vₜ) − E(x₀,0)] / [E(0.5,0) − E(x₀,0)] 汇总。它衡量相对起点增加了多少机械能，不参与训练。离散更新、左边界速度清零和终点剩余速度都会影响这个量，不能将它解释为到顶概率。

十种子合计，第 3 块到顶 70 局，其中 41 局前 100 步尚未双向施力。第 5 块，482 局出现双向施力，477 局到顶。只有双向动作也不够，离线结束时已有 88 局双向施力但无一成功。换向时间与速度积累需要同时看。

![同一起点的动作](figures/example.png)

[固定汇总](fixed/groups.csv) · [逐局指标](fixed/episodes.csv.gz) · [时点间的成败变化](fixed/transitions.csv) · [分种子变化](fixed/transitions_by_seed.csv) · [原始状态与动作](tracks/)

## 5　同位置翻转速度的补充查询

观察首批重放后增加，独立于真实到顶率。沿用步骤 5 固定状态库的测试部分 80 条轨迹。5,120 个点去掉零速度后留下 5,028 个点。在位置和速度绝对值相同时分别输入负、正速度。每个模型先算百分比，再平均首批五个模型。

{signs}

“换动作”包括与滑行之间的切换。“双向顺势”要求负速度左推、正速度右推。起点区只取位置在 -0.6 到 -0.4 的 2,077 对输入，速度仍为非零。这些人工配对用于比较对速度的响应，翻转后的状态未必是策略自身经历过的状态。顺势施力也不保证是最优动作。

[补充设计](direction.zh-CN.md) · [所有模型与时点](direction/by_seed.csv) · [分组](direction/groups.csv) · [原始动作预测](direction/predictions.npz)

## 6　数据量与核验

- 配对沿用 45 条原在线曲线。另读 15 条已有换头曲线。新增 45 条只清空 Adam 的曲线，各训练 270 块。新增在线交互 {t["interactions"]:,} 步、更新 {t["updates"]:,} 次。新增离线更新为 0。训练进程累计计时约 {t["seconds"]/3600:.2f} 小时，包含并发运行的时间，不能解释为实际等待时间。
- 读取 {t["total"]} 个条件与时点组合。清空前后的 45 个第 0 块模型共享相同预测，复用重放。实际检查 {t["unique"]} 份重放文件，共 {t["unique_rollouts"]:,} 局、{t["transitions"]:,} 次转移。其中 {t["original_rollouts"]:,} 局有旧固定复测记录，已逐局核对起点、最大位置、回报、到顶标记和三种动作计数。
- 所有重放重新用独立动力学计算每一步位置、速度与终止标志。网页从原始双精度起点和记录动作重放。有一局的一个速度值存在跨语言舍入差异，该局直接载入原始观测。全部观测在浏览器与 Node.js 中均通过逐位哈希核验。时间轴显示动作前状态和下一动作。在线评价、固定复测、成对输入查询分别计量。
- 以实际训练目录和条件种子组合去重，包含此前 235 条与本次新增 45 条，共 280 条。重复引用的曲线只计一次。旧报告和原登记表仍保留相应阶段的统计范围。

[逐条训练成本](online/costs.csv) · [消融与重放清单](audit.json) · [速度查询清单](direction/audit.json) · [总索引](inventory/runs.csv)
"""


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    s=Study()
    check(PDF.exists() and (DOCS/"MountainCar轨迹回放.html").exists(),"produce book and replay first")
    check(digest(BASE/"全部实验索引.md")==obj(BASE/"inventory/audit.json")["table"],"inventory")
    for target,text in [(DOCS/(TITLE+".md"),summary(s)),(BASE/"REPORT.zh-CN.md",appendix(s))]:
        content=(text.strip()+"\n").encode("utf-8")
        if args.verify:
            check(target.read_bytes()==content,"stale "+str(target))
        else:
            tmp=target.with_suffix(".md.tmp")
            tmp.write_bytes(content)
            tmp.replace(target)
        print(target,len(text))


if __name__=="__main__":
    main()
