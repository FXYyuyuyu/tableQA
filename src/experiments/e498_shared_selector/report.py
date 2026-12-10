"""Render the replay, oracle diagnostics, and paired database bootstrap."""
from pathlib import Path
import json
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
groups=[('sparc','train'),('cosql','train'),('sparc','dev'),('cosql','dev')]
results={d:read(H/f'result_{d}.json') for d in ('sparc','cosql')}
def fmt(v):return ' · '.join('/'.join(map(str,x)) for x in v)
lines=['# e498 选择端条件共享、同错链对与信念回放','','在完整七链提交上仅干预追问。训练镜像分别为 420/600 段，dev 为 422/293 段。固定原生成轨迹，0 次新增模型调用。QM 与 IM 分别记赢/输，参照为 e422，候选槽用已有 TS 评分。训练结果采用五折按数据库留出，开发集仅用与其数据库无交集的训练库拟合计数及模型。每簇保留固定代表；对应原提交的簇沿用原 SQL 与评分，避免因更换代表混入收益。','',
'| 方法 | SParC 训练留出 | CoSQL 训练留出 | SParC dev | CoSQL dev |','|---|---|---|---|---|']
for arm in ['grounded','validated_carry','penalty','flat_penalty','tie_penalty','conditional','combined','belief','overlap','fields','complete_fields','logistic','boost']:
    lines.append('| '+arm+' | '+' | '.join(fmt(results[d]['oof' if s=='train' else s][arm]) for d,s in groups)+' |')
lines+=['','grounded 是 e497 当轮组件核验加有依据的谓词继承。validated_carry 额外要求归入接收结果簇的链对中至少一对同错同簇率不高于训练链对中位数，未通过则退回 e496。该项在归档改选点上做门控，未重生成。独立的 carry.py 逐轮维护本臂历史，测试常规规则放弃后、上轮前两代表共有谓词且本轮两条链同簇支持时再改选。此扩展相对 grounded 在四组的 QM、IM 都是 0/0。','',
'penalty 的矩阵元素为两槽都 TS 错且执行同簇的次数除以两槽都可执行的追问数。簇大小减去簇内各对的该频率；flat_penalty 用链对平均频率，tie_penalty 限定同票。仅在基准簇位于原始领先位置时介入。conditional 只在训练的同票竞争中估计每对槽同意时共同错误的条件概率，向总体均值收缩 10 个观测。矩阵和每折结果见 result JSON。combined 优先采用归档 e497 改选，其他追问采用 penalty。组合表使用固定 e497 决策，另用 rolling.py 在同一固定候选池上逐轮写回组合实际提交。','',
'belief 在有回指且无重置信号时对所有上轮簇递归传播归一化分布。转移系数为 1 加值集合 Jaccard 和历史谓词保留率的均值，当前票数作发射分。overlap 只用 Jaccard。其他轮从本轮票数更新信念。对已有获胜簇的严格劣势才改选。','',
'fields 与 complete_fields 固定行来源、连接、过滤、排序等骨架，再比较前两簇的具体输出字段。前者需要问句点名新增字段及另一执行簇的结构化声明支持；后者还允许减列，要求问句点名保留字段且外簇完整声明相符。按训练中可解析的普通金标投影统计声明字段精度，对分解方式分组加权，候选至少一位供体精度需达 0.5。此口径不含未结构化或无法解析声明。','',
'模型比较使用代表 SQL 的 TS 为标签，训练只用有竞争且可映射的追问。特征包括七槽成员、票数与占比、原提交标记、是否空集、列数、操作和投影类型提示、前轮谓词和结果重叠，以及在临时 SQLite 视图里按 rowid 去掉约五分之一记录后簇成员仍同答的占比。临时视图用来产生分歧，可能打破外键分布。模型超参数固定。','',
'## 错选的结构差异与作用上界','','每项统计与至少一条 TS 正确候选有该类 SQL AST 差异的追问，可重复计数。括号内为存在仅该类不同的正确候选。按作用域尽可能规范化表列及别名；语法差异并非语义错误归因。','','| 类别 | SParC 训练 | CoSQL 训练 | SParC dev | CoSQL dev |','|---|---|---|---|---|']
for j,name in enumerate(['投影与去重','WHERE/HAVING','来源与连接','分组排序截断','集合运算']):
    cells=[]
    for d,s in groups:
        c=results[d]['diagnostic'][s]['counts'];cells.append(f"{c.get('any_'+str(j),0)} ({c.get('only_'+str(j),0)})")
    lines.append('| '+name+' | '+' | '.join(cells)+' |')
for k,name in [('parent_predicate','正确槽有前两父代表的字面谓词而提交缺失'),('parent_predicate_two','再要求两个本轮槽保留'),('parent_predicate_two_ref','再要求回指且无重置')]:
    lines.append('| '+name+' | '+' | '.join(str(read(H/f'carry_{s}_{d}.json')['counts'].get(k,0)) for d,s in groups)+' |')
lines+=['','上界使用金标仅作事后计数，范围是可解析的简单 SELECT、前两簇固定代表和按 SQL 字面谓词匹配的继承规则。其他语义等价表达或其他类型共享可以超过该计数。','',
'## 开发集不确定性','','以数据库为抽样单位、每次带放回抽取原库数，10,000 次，以下是相对 e422 的 QM 净百分点和描述性 95% 区间。dev 多次用于探索。']
for d in ('sparc','cosql'):
    feat=read(H/f'features_dev_{d}.json'); dbs=sorted({r['db'] for r in feat});n=Counter(r['db'] for r in feat)
    for a in ('penalty','combined'):
        net=Counter()
        for r in results[d]['flips']['dev']:net[r['db']]+=int(r[a])-int(r['base'])
        ix=np.random.default_rng(498).integers(len(dbs),size=(10000,len(dbs)))
        ci=np.percentile(100*np.array([net[k] for k in dbs])[ix].sum(1)/np.array([n[k] for k in dbs])[ix].sum(1),[2.5,97.5])
        lines.append(f'- {d} {a} {100*sum(net.values())/len(feat):+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]。')
lines+=['','运行顺序为 build.py、field_options.py（参数为数据集、train/dev）、evaluate.py（参数为数据集）、carry.py（数据集、train/dev）、report.py。result JSON 包含矩阵、折结果、配对边际、诊断和翻转事件。']
lines+=['','## 组合提交的逐轮写回','','下表用各臂真实上一轮提交作为公共锚点，候选生成不变。','','| 集合 | 相对原提交 QM · IM | 相对冻结 e497 决策 QM · IM | 改变 SQL 的轮数 |','|---|---|---|---|']
for d,s in groups:
    roll=read(H/f'rolling_{s}_{d}.json');lines.append(f"| {d} {s} | {fmt(roll['vs_original'])} | {fmt(roll['vs_fixed'])} | {roll['changed_sql']} |")
(H/'RESULTS.md').write_text('\n'.join(lines)+'\n')
