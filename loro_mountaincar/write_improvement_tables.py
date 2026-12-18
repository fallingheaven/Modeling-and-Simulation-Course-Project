"""Produce Chinese lookup tables from the two audited registries. No training."""
import argparse
from collections import OrderedDict
from pathlib import Path

from compare_improvements import DEST
from status_improvements import OUT, cases, read
from verify_improvements import csvrows, sha, require, checksums, good_equal

TITLES = OrderedDict([
    ('本地原提示、教师与训练设置', 'A B C14 F Z P S T D BC'),
    ('本地 7B 的标签错位与换头', 'Dperm BCperm Raw HeadA HeadD HeadBC'),
    ('公开评分、等长裁剪和成功示范', 'JSoff JSon JSeq JSdemo JSD JSBC'),
    ('作者 32B 的学习目标与标签错位', 'R RD RBC Rperm RBCperm'),
    ('作者 7B 等长裁剪', 'M7 M7D M7BC'),
    ('作者 32B 的动作前状态', 'Rstd RDstd RBCstd'),
    ('作者 32B 的前十局', 'R10 R10D R10BC'),
    ('作者 32B 的换头', 'HeadR HeadRD HeadRBC'),
])
MEANING = {
    'A':'7B 原版', 'B':'加蓄力提示', 'C14':'改用 14B', 'F':'选 10 局', 'Z':'零速写静止', 'P':'数字三选一',
    'S':'动作前状态', 'T':'目标间隔 1,000', 'D':'加动作监督', 'BC':'行为克隆',
    'Dperm':'错位监督', 'BCperm':'错位克隆', 'Raw':'随机初始化', 'HeadA':'原版编码器',
    'HeadD':'监督编码器','HeadBC':'克隆编码器',
    'JSoff':'只改离线奖励', 'JSon':'只改在线奖励', 'JSeq':'等长 7B',
    'JSdemo':'试算示范', 'JSD':'试算加监督', 'JSBC':'试算克隆',
    'R':'原版', 'RD':'加动作监督', 'RBC':'行为克隆', 'Rperm':'错位监督', 'RBCperm':'错位克隆',
    'M7':'原版', 'M7D':'加动作监督', 'M7BC':'行为克隆',
    'Rstd':'原版', 'RDstd':'加动作监督', 'RBCstd':'行为克隆',
    'R10':'原版', 'R10D':'加动作监督', 'R10BC':'行为克隆',
    'HeadR':'原版编码器', 'HeadRD':'监督编码器', 'HeadRBC':'克隆编码器',
}
CONFIRM='A D BC Dperm BCperm R RD RBC'.split()
COHORTS={'initial':'首批', 'confirm':'复核', 'combined':'两批合计'}
# Validate the full historical registry above the presentation layer.
ARCHIVE_ONLY = {'C14'}


def show(x, signed=False):
    value=float(x)
    if abs(value)<.005 and value!=0:
        return ('+' if signed and value>0 else '')+f'{value:.4f}'.replace('-','−')
    return (f'{value:+.2f}' if signed and value!=0 else f'{value:.2f}').replace('-','−')


def make_lines():
    index=read(DEST/'audit.json')
    require(index['complete'] and index['cases']==len(list(cases())), 'missing cases')
    checksums(DEST,'audit.json')
    for _,a,s,_,_,test,_ in cases():
        require(sha(test/'summary.json')==index['inputs'][f'{a}_{s}'], 'stale report')
    groups={(r['cohort'],r['arm']):r for r in csvrows(DEST/'groups.csv')}
    arms=[a for seq in TITLES.values() for a in seq.split()]
    require(len(arms)==len(set(arms)) and set(arms)==set(MEANING),'method keys')
    planned={('initial',a) for a in arms} | {(c,a) for a in CONFIRM for c in ['confirm','combined']}
    require(planned==set(groups),'missing or additional registered method')
    extra=OUT/'jev_score/continuity'
    checksums(extra,'audit.json')
    more=read(extra/'audit.json')
    for key,sha256 in more['inputs'].items():
        if key.startswith('JSboth_'):
            original=extra/key.split('_')[-1]/'tests/summary.json'
            require(sha256==sha(original), 'continuity provenance')
        else:
            require(sha256==index['inputs'][key], 'reference versions do not match')
    for row in csvrows(extra/'groups.csv'):
        key=row['cohort'],row['arm']
        if row['arm']=='JSboth':
            groups[key]=row
        else:
            old=groups[key]
            require(row.keys()==old.keys() and all(v==old[col] or (v and good_equal(v,old[col]))
                    for col,v in row.items()), 'repeated reference changed')
    labels={**MEANING,'JSboth':'两阶段公开评分'}
    current=[r for (cohort,arm),r in groups.items() if cohort!='combined' and arm not in ARCHIVE_ONLY]
    conditions=len({r['arm'] for r in current})
    runs=sum(int(r['n']) for r in current)
    lines=['# 单因素对照与补充检验','',
           f'当前分析纳入 {conditions} 个条件、{runs} 条在线训练曲线。重复列出的参照组和两批合计不重复计数。[归档范围](REPRODUCE.zh-CN.md)','',
           '[研究结论](REPORT.zh-CN.md) · [方法](design.zh-CN.md) · [机制检验](followups.zh-CN.md) · [32B 验证](validation32.zh-CN.md) · [复核](REPRODUCE.zh-CN.md)','',
           '首批 42069–42073，每组五个训练种子。复核 42074–42078，与首批使用相同示范。两批合计只合并同一种条件，没有新增训练。每块先训练 200 步，再贪心评估一局。原始环境回报越高越好，均值不包含示范回报或上一轮历史。','',
           '“提前”统计逐块评估中回报高于 −200 的次数，恰好在第 200 步到顶不会计入。“达标”统计至少一次连续十块均值达到 −170 的种子数。末十块也达到这一水平的种子见“末达标”。固定测试按真实终止标志计数，每个模型复测同一批 64 个起点。三列依次为在线训练前、第 10 块和末块的到顶次数。','',
           '[逐组指标](comparison/groups.csv) · [按快照的动作与控制表现](comparison/snapshots.csv) · [主实验及补充逐种子](analysis/by_seed.csv) · [32B 验证逐种子](archive32/analysis/by_seed.csv)','']
    def block(title,cohort,keys):
        n=10 if cohort=='combined' else 5
        lines.extend(['## '+title,'',f'每组 {n} 个种子，固定测试每个时点共 {n*64} 次。','',
        '| 组别 | 块数 | 全段均值 | 前 50 | 后 50 | 提前 | 达标 | 末达标 | 训练前 | 第 10 块 | 末块 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for a in keys:
            if a in ARCHIVE_ONLY:
                continue
            r=groups[cohort,a]
            require(int(r['n'])==n and int(r['tests'])==64*n, 'incomplete table')
            values=[a+' '+labels[a],r['blocks'],show(r['avg']),show(r['first50']),show(r['last50']),
                    r['early']+'/'+r['evals'],r['n170'],r['end170'],r['fixed0'],r['fixed10'],r['fixedend']]
            lines.append('| '+' | '.join(values)+' |')
        lines.append('')
    for title,seq in TITLES.items():
        block(title,'initial',seq.split())
    lines.extend(['以下追加一个条件、五个种子。A、JSoff 和 JSon 都复用上表数据，JSboth 仅新增在线曲线。[四组成本与来源](jev_score/continuity/audit.json)',''])
    block('追加的奖励一致性检验','initial',['A','JSoff','JSon','JSboth'])
    block('复核的五个新种子','confirm',CONFIRM)
    block('两批训练种子合并','combined',CONFIRM)
    lines.extend(['## 逐种子配对差','',
        '每个数值为左组减右组。全段、前 50 和后 50 采用相同在线块数。R10 系列与 30 局组比较时，两侧只用前 270 块，末块也都取第 270 块。胜、平、负按每对训练种子的全段平均回报计算。剔除一对后的范围用于衡量单个种子的影响，不能当成置信区间。','',
        '[全部配对差](comparison/effects.csv) · [各训练种子的配对差](comparison/pairs.csv) · [每条运行的成本和来源](costs/by_run.csv)',''])
    diff=csvrows(DEST/'effects.csv')
    diff.extend(r for r in csvrows(extra/'effects.csv') if r['arm']=='JSboth')
    for c,title in COHORTS.items():
        lines.extend(['### '+title,'',
        '| 组别差 | 块数 | 全段 | 前 50 | 后 50 | 胜 / 平 / 负 | 逐一剔除后的均差范围 | 末块到顶次数差 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for r in diff:
            if r['cohort']!=c or r['arm'] in ARCHIVE_ONLY or r['reference'] in ARCHIVE_ONLY:
                continue
            require(sum(int(r[k]) for k in ('wins','ties','losses'))==int(r['n']), 'pair count')
            vals=[r['arm']+' − '+r['reference'],r['blocks'],show(r['delta'],True),show(r['delta50'],True),
                  show(r['delta_last50'],True),' / '.join(r[k] for k in ('wins','ties','losses')),
                  show(r['loo_min'],True)+' 至 '+show(r['loo_max'],True),r['delta_fixedend'].replace('-','−')]
            lines.append('| '+' | '.join(vals)+' |')
        lines.append('')
    return '\n'.join(lines)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    opt=parser.parse_args()
    content=make_lines()
    target=OUT/'全部对照.md'
    if opt.verify:
        require(target.read_text(encoding='utf-8')==content,'table text mismatch')
    else:
        target.write_text(content,encoding='utf-8')
    print(target.name,len(content),'characters')
