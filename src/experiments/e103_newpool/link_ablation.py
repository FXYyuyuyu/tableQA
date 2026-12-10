#!/usr/bin/env python3
"""模式链接前置的归因:损失来自"漏表"、"子图本身"还是"附给生成步的链接提示"?

三条路线除下述差别外生成配置完全相同(展开推理 + 标注行程式 + 自身完整输出历史 + 用词类比 k=6):
  r1  全库
  r8b 链接子图(链接表 ∪ 上一轮表 ∪ 外键桥接表),不附提示
  r8  同样的子图 + 附"链接出的列 / 取值"提示
比较:官方指标;整体 / 第 0 轮 / j≥1;按 gold 表是否全部保留分组;投影漂移(预测投影列数 ≠ gold)。
"""
import json, re, sys
import numpy as np
from collections import defaultdict

sys.path.insert(0, 'src'); sys.path.insert(0, '.')
from mtsql.common import bootstrap_paths
bootstrap_paths()
from experiments.e042_density import prune as P

H = 'src/experiments/e103_newpool'
RUNS = {'r1': 'r1_labelled_lexical_27b', 'r8b': 'r8b_linkprune_27b', 'r8': 'r8_schemalink_27b'}
LABEL = {'r1': '全库(r1)', 'r8b': '子图·不附提示(r8b)', 'r8': '子图+链接提示(r8)'}


def ts_of(fn, ids):
    out = {i: {} for i in ids if i}
    for l in open(f'{H}/{fn}', encoding='utf-8'):
        r = json.loads(l)
        for i, c in zip(ids, r['cands']):
            if i:
                out[i][(str(r['dialog_id']), r['turn_id'])] = bool(c['ts'])
    return out


TS = {}
TS.update(ts_of('cache27.jsonl', ['r1', None, None, None, None, None]))
TS.update(ts_of('cache27_gen2.jsonl', [None, 'r8', None, None, None]))
TS.update(ts_of('cache27_r8b.jsonl', ['r8b']))
keys = sorted(TS['r1'], key=lambda k: (int(k[0]), k[1]))
DLG = np.array([int(k[0]) for k in keys])
A = {r: np.array([TS[r][k] for k in keys]) for r in TS}
T0 = np.array([k[1] == 0 for k in keys])


def ci(a, b, sub, n=2000):
    d = defaultdict(list)
    for v, g, s in zip(a.astype(int) - b.astype(int), DLG, sub):
        if s:
            d[g].append(v)
    uq = sorted(d); rng = np.random.RandomState(0); o = []
    for _ in range(n):
        smp = rng.choice(uq, len(uq), replace=True)
        o.append(100 * sum(sum(d[x]) for x in smp) / max(sum(len(d[x]) for x in smp), 1))
    o = np.array(o)
    return np.percentile(o, 2.5), np.percentile(o, 97.5), 100 * (o > 0).mean()


def traces(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def top_ncols(sql):
    s = re.sub(r'\s+', ' ', (sql or '').strip().lower())
    m = re.match(r'select (?:distinct )?(.*?) from ', s)
    if not m:
        return -1
    depth, n = 0, 1
    for ch in m.group(1):
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        elif ch == ',' and depth == 0:
            n += 1
    return n


TR = {r: traces(run) for r, run in RUNS.items()}


def kept(r, k):
    m = re.search(r'(?im)^LINKED:.*?kept=([^;]*);', (TR[r].get(k) or {}).get('response') or '')
    kt = m.group(1).strip() if m else 'ALL'
    return None if (not kt or kt == 'ALL') else set(kt.split(','))


GOLD_T = {k: (P.oracle_keep(TR['r1'][k]['gold']) or set()) for k in keys}
full = {r: np.array([(kept(r, k) is None) or (GOLD_T[k] <= kept(r, k)) for k in keys]) for r in ('r8', 'r8b')}

print(f'{"":<22}{"QM-EM":>7}{"QM-TS":>7}{"IM-TS":>7}{"修复后TS":>9}{"第0轮":>7}{"j≥1":>7}{"投影列数≠gold":>13}')
for r in ('r1', 'r8b', 'r8'):
    m = json.load(open(f'src/runs/{RUNS[r]}/metrics.json'))
    drift = np.mean([top_ncols(TR[r][k]['pred_sql']) != top_ncols(TR[r][k]['gold']) for k in keys])
    print(f'{LABEL[r]:<20}{100*m["ts"]["qm_em"]:7.2f}{100*m["ts"]["qm_ts"]:7.2f}{100*m["ts"]["im_ts"]:7.2f}'
          f'{100*A[r].mean():9.2f}{100*A[r][T0].mean():7.2f}{100*A[r][~T0].mean():7.2f}{100*drift:12.1f}%')

same = np.mean([kept('r8', k) == kept('r8b', k) for k in keys])
rec = np.mean([len(GOLD_T[k] & kept('r8b', k)) / len(GOLD_T[k]) for k in keys
               if GOLD_T[k] and kept('r8b', k) is not None])
print(f'\nr8b 子图:gold 表召回 {100*rec:.1f}% | 全召回轮 {100*full["r8b"].mean():.1f}% | 与 r8 子图完全相同的轮 {100*same:.1f}%')

ALLT = np.ones(len(keys), bool)
print('\n=== 归因(逐对话自助 95%CI)===')
for x, y, what, sub, sname in (
        ('r8b', 'r1', '子图效应(只剪枝 vs 全库)', ALLT, '全部'),
        ('r8b', 'r1', '子图效应', full['r8b'], 'r8b 全召回轮'),
        ('r8', 'r8b', '提示效应(附提示 vs 不附)', ALLT, '全部'),
        ('r8', 'r8b', '提示效应', full['r8'] & full['r8b'], '两者都全召回的轮'),
        ('r8', 'r1', '合计(r8 vs 全库)', ALLT, '全部')):
    lo, hi, p = ci(A[x], A[y], sub)
    d = 100 * (A[x][sub].mean() - A[y][sub].mean())
    w = int((A[x] & ~A[y] & sub).sum()); l = int((~A[x] & A[y] & sub).sum())
    print(f'  {what:<24}[{sname}, n={sub.sum()}] Δ {d:+.2f} | 赢/输 {w}/{l} | [{lo:+.2f},{hi:+.2f}] | P(Δ>0) {p:.0f}%')
