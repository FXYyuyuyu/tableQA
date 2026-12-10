"""Build full-denominator tables with uncertainty and attribution for new coverage."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

H=Path(__file__).resolve().parent
read=lambda p:json.loads((H/p).read_text())
fmt=lambda p:'/'.join(map(str,p))
paired=lambda p:' · '.join(fmt(v) for v in p)
ds_list=('sparc','cosql')
report=read('result.json')
lines=['# e504 异族槽位、数据库留出与同轮共享','',
       '所有固定组合均从首问运行完整对话。六槽加按需接收的对照也回放了完整 dev，从首问起累计 QM 与 IM。表中均为 TS 配对赢/输。两个 dev 数据集此前多次用于探索。','',
       '## 槽位与删槽消融','',
       '固定异族 P1 的提示策略。替换位置指定移除的 Qwen 链及平票优先级，不能将两种影响简单相加。相同多数票和同簇首槽选代表构成严格匹配对照。','',
       '| 数据 | Llama 所在位置 | 相对 Qwen 七槽 QM · IM | 仅删除该 Qwen 槽相对七槽 | 再加 Llama 相对仅删槽 | Llama 移至平票末位时相对七槽 | 覆盖新增/丢失 |',
       '|---|---|---|---|---|---|---|']
for ds in ds_list:
 for k in range(1,8):
    d=report[ds]['fixed'][f'llama@P{k}']
    lines.append(f"| {ds} | P{k} | {paired(d['native'])} | {paired(d['drop_vs_native'])} | {paired(d['deletion'])} | {paired(d['foreign_last'])} | {fmt(d['coverage'])} |")
lines+=['','## 按数据库留出选择配置','',
        '候选含原七槽、21 个单替换，以及 42 个 Llama 与 DeepSeek-Coder 双替换。按数据库名同时排除 SParC 和 CoSQL 中的该库。只用余下库的 QM，再用 IM、较少替换和名称破同分。两套允许的替换数上限得到同一组折外预测。','',
        '| 数据 | 配置选择数据 | 相对 Qwen 原多数票 QM · IM | 相对正式 e498 QM · IM | 覆盖新增/丢失 | 新覆盖中提交正确 |',
        '|---|---|---|---|---:|---:|']
for ds in ds_list:
 rows=read(f'rows_{ds}.json')
 for test,desc in [('held_db_2','两语料其余数据库'),('cross_corpus_2','另一语料且排除同库')]:
    d=report[ds]['tests'][test];s=d['scores'];w=d['winners']
    gain=[r for r in rows if not r['arms']['native'][1] and r['arms'][w[r['db']]][1]]
    hits=sum(r['arms'][w[r['db']]][0] for r in gain)
    lines.append(f"| {ds} | {desc} | {paired(s['native'])} | {paired(s['e498'])} | {fmt(s['coverage'])} | {hits}/{len(gain)} |")
lines+=['','两语料联合留出时，在两集各 18/20 个留出库选择 Llama 替换 P3，其余 2 个库保留原七槽。原 Qwen 七槽的普通多数票本身相对 e498 已有差距。异族组合对 e498 的差值同时包含选择器差异。','',
        '## 六条独立链加一个按需接收槽','',
        '第一波为 Llama P1 与 Qwen P2/P3/P5/P6/P7，每轮都持有各自私有历史。首问直接提交六槽结果。若追问中第七票可能改变胜出簇，才运行无状态 Qwen 接收槽。接收槽读取截至当前的问句。在同一批触发轮比较不给材料、给 Qwen P5 的当轮 INTENT/OPERATION/COREF、给 Llama P1 的同类材料。屏蔽模型身份、票数、供体 SQL 和执行结果。供体没有提供可解析字段时，该臂退回普通请求；具体卡片数见 JSON。','',
        '| 数据 | 触发/全部追问 | 每轮平均调用 | 单槽正确（普通/Qwen/Llama）| Llama 对普通 QM · IM | Qwen 对普通 QM · IM | Llama 对 Qwen QM · IM | Llama 对 e498 QM · IM |',
        '|---|---:|---:|---|---|---|---|---|']
detail={}
for ds in ds_list:
 d=read(f'exchange_{ds}.json');s=d['stats']
 lines.append(f"| {ds} | {d['triggered']}/{d['followups']} | {6+d['triggered']/d['turns']:.3f} | {fmt([s[a+'_correct'] for a in ('control','qwen','llama')])} | {paired(d['vs_control']['llama'])} | {paired(d['vs_control']['qwen'])} | {paired(d['vs_qwen']['llama'])} | {paired(d['vs_e498']['llama'])} |")
 gains,loss=d['vs_control']['llama'][0];p=binomtest(gains,gains+loss).pvalue if gains+loss else 1.
 bydb=Counter();num=Counter()
 for r in read(f'rows_{ds}.json'):num[r['db']]+=1
 for e in d['events']:
    r=e['outcome'];bydb[e['db']]+=int(r['llama'])-int(r['control'])
 dbs=sorted(num);ix=np.random.default_rng(504).integers(0,len(dbs),(5000,len(dbs)))
 effects=100*np.array([bydb[k] for k in dbs])[ix].sum(1)/np.array([num[k] for k in dbs])[ix].sum(1)
 detail[ds]=dict(p=float(p),net_pp=100*(gains-loss)/d['turns'],db_ci=np.quantile(effects,[0.025,0.975]).tolist())
lines+=['','共享臂相对普通接收臂的完整开发集 QM 净百分点与描述性区间（按数据库重抽样 5,000 次）如下。']
for ds,a in detail.items():
 lines.append(f"- {ds} {a['net_pp']:+.2f} [{a['db_ci'][0]:+.2f}, {a['db_ci'][1]:+.2f}]，逐轮配对符号检验双侧 p={a['p']:.3f}。")
lines+=['','主对照使用同一六槽、同一生成与触发预算。异族材料包含多个中间字段，实验没有再拆分每个字段的贡献。相对 e498 的比较还涉及骨干、提示配置和选择器变化。固定组合数据集只有 dev；留库重放为探索性验证。','',
        '使用 CoE-SQL 环境、PYTHONPATH=src:.。分别为两个数据集运行 replay.py 构建固定池，再无参数运行同脚本汇总。随后为两个数据集运行 exchange.py，并用 report.py 生成本文。result.json 保存全部配置和留库决策，exchange 文件保存所有触发轮、供体字段、接收槽 SQL 和 TS。']
(H/'RESULTS.md').write_text('\n'.join(lines)+'\n')
