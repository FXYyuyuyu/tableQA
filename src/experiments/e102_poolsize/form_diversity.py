#!/usr/bin/env python3
"""同数对照(各 6 个)下的"不同查询写法数":重复采样 vs 多条推理路线。

执行结果口径把语义等价的改写并成一票,天然偏低(1.46 / 1.66);
本脚本改用**查询写法**口径 —— 归一化大小写、空白、引号风格与末尾分号后仍不相同即计为两种写法。

两臂:
  臂 A  同一提示 × temp=0.8 重复生成 6 个(greedy + 5 采样),147 轮
        src/runs/e021_think_selfcons_precheck/traces.jsonl
  臂 B  同一基座 × 6 条推理路线(去掉两个只改检索条数的候选),同一批 147 轮
        src/experiments/e081_contrastive/cache.jsonl
两臂候选数相同(均为 6),轮次集合相同(147 轮全部对齐),故可直接比较。
另附全量 1203 轮上的 6 路线与 8 候选数值供参考。

用法: PYTHONPATH=src:. python src/experiments/e102_poolsize/form_diversity.py
"""
import json, os, re, sys
import numpy as np

sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql.genutil import ex_correct

HERE = os.path.dirname(os.path.abspath(__file__))
E081 = 'src/experiments/e081_contrastive'
DROP = ('e054_retrieval', 'e056_retr_k8')          # 与主候选只差检索条数(k=4 / k=8)


def norm_form(s):
    """查询写法口径:大小写、空白、引号风格、末尾分号归一,其余差异均视为不同写法。"""
    s = (s or '').strip().rstrip(';').replace('"', "'").replace('`', '')
    return re.sub(r'\s+', ' ', s).strip().lower()


def dist6(ndistinct):
    """1..6 的分布(个数 / 百分比 / 均值)。"""
    n = len(ndistinct)
    c = [int(sum(1 for x in ndistinct if x == k)) for k in range(1, 7)]
    return dict(counts=c, pct=[100 * x / n for x in c],
                mean=float(np.mean(ndistinct)), n_turns=n)


# ---------- 臂 A:同一提示 × 温度采样 ----------
T = [json.loads(l) for l in open('src/runs/e021_think_selfcons_precheck/traces.jsonl',
                                 encoding='utf-8')]
SQL_A = [[r['pred_sql']] + list(r['candidates']) for r in T]
nd_A = [len({norm_form(s) for s in q}) for q in SQL_A]
main_wrong_A = np.array([not bool(ex_correct(q[0], r['gold'], r['db_id']))
                         for r, q in zip(T, SQL_A)])

# ---------- 臂 B:同一基座 × 6 条推理路线 ----------
R = [json.loads(l) for l in open(f'{E081}/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
KEEP = [i for i, n in enumerate(NAMES) if n not in DROP]
ids = {(r['dialog_id'], r['turn_id']) for r in T}
sub = [r for r in R if (r['dialog_id'], r['turn_id']) in ids]
assert len(sub) == len(T), '两臂轮次未对齐'

nd_B = [len({norm_form(r['cands'][i]['sql']) for i in KEEP}) for r in sub]
main_wrong_B = np.array([not bool(r['cands'][KEEP[0]]['ts']) for r in sub])

nd_B_full = [len({norm_form(r['cands'][i]['sql']) for i in KEEP}) for r in R]
nd_8_full = [len({norm_form(c['sql']) for c in r['cands']}) for r in R]
mw_full = np.array([not bool(r['cands'][0]['ts']) for r in R])

OUT = dict(
    metric='不同查询写法数(归一化大小写/空白/引号/分号后仍不同即计为两种)',
    n_turns=len(T), k=6,
    routes=[NAMES[i] for i in KEEP],
    arm_a=dict(label='同一提示 × 温度采样 0.8 × 6 次', **dist6(nd_A),
               mean_main_wrong=float(np.array(nd_A)[main_wrong_A].mean())),
    arm_b=dict(label='同一基座 × 6 条推理路线', **dist6(nd_B),
               mean_main_wrong=float(np.array(nd_B)[main_wrong_B].mean())),
    ref=dict(routes6_full_dev=float(np.mean(nd_B_full)),
             routes6_full_dev_main_wrong=float(np.array(nd_B_full)[mw_full].mean()),
             cands8_full_dev=float(np.mean(nd_8_full)),
             cands8_full_dev_main_wrong=float(np.array(nd_8_full)[mw_full].mean())),
)
json.dump(OUT, open(os.path.join(HERE, 'form_dist.json'), 'w'), ensure_ascii=False, indent=1)

print(f"同一批 {OUT['n_turns']} 轮,各 6 个候选:")
for a in ('arm_a', 'arm_b'):
    d = OUT[a]
    print(f"  {d['label']:<28} 平均 {d['mean']:.2f} 种写法 "
          f"(主候选答错的轮次 {d['mean_main_wrong']:.2f});"
          f" 只有 1 种的轮次 {d['pct'][0]:.1f}%,≥4 种 {sum(d['pct'][3:]):.1f}%")
print(f"参考(全量 1203 轮):6 路线 {OUT['ref']['routes6_full_dev']:.2f} "
      f"(主候选答错 {OUT['ref']['routes6_full_dev_main_wrong']:.2f}) | "
      f"8 候选 {OUT['ref']['cands8_full_dev']:.2f} "
      f"(主候选答错 {OUT['ref']['cands8_full_dev_main_wrong']:.2f})")
print('写出', os.path.join(HERE, 'form_dist.json'))
