#!/usr/bin/env python3
"""e133 诊断:深轮下滑是"历史累积噪声"还是"深轮本身更难"?
对照组 = 历史长度恒定的路线。看"上一轮答对"条件下本轮正确率随深度的变化,以及同深度内历史长度与对错的关系。"""
import json, re
from collections import defaultdict
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
ROUTES = [('e057 首轮池(长历史·含think)', 'e120_e057_fp_embed', 'long'), ('e055 首轮池(长历史·含think)', 'e115b_first_pool_form', 'long'),
          ('e057 去think历史', 'e129b_e057fp_nothinkhist', 'mid'), ('e005 不展开(结构块)', 'e121c_e005_local', 'mid'),
          ('编辑式(恒定短)', 'e117b_edit', 'const'), ('B 链式+上轮SQL(恒定短)', 'e132b_chainrw_prevsql', 'const'),
          ('NL 仅问句', 'e121e_nl_local', 'const'), ('真·裸基线', 'e125a_bare_think', 'long')]
D = lambda t: min(R[t]['turn_id'], 3)
print('"上一轮答对"条件下本轮正确率(%),按深度;括号为轮数')
print(f'{"路线":<28}{"轮1":>12}{"轮2":>12}{"轮3+":>12}{"轮1→轮3+ 跌幅":>14}')
for nm, k, _ in ROUTES:
    row = []
    for d in (1, 2, 3):
        idx = [t for t in range(N) if D(t) == d and ts(k, t - 1)]
        row.append((100 * sum(ts(k, t) for t in idx) / max(len(idx), 1), len(idx)))
    print(f'{nm:<30}' + ''.join(f'{a:>7.1f}({n:>3})' for a, n in row) + f'{row[2][0]-row[0][0]:>12.1f}')
print('\n"上一轮答对"且 gold 本轮是否需要继承上一轮条件(同深度拆开):')
import sqlglot
from sqlglot import exp
def conj(s):
    try: a = sqlglot.parse_one(s, read='sqlite')
    except Exception: return None
    w = a.args.get('where')
    if not w: return frozenset()
    xs = w.this.flatten() if isinstance(w.this, exp.And) else [w.this]
    return frozenset(' '.join(x.sql().lower().split()) for x in xs)
GC = [conj(r['gold']) for r in R]
print(f'  gold 条件数均值:轮1 {sum(len(GC[t] or ()) for t in range(N) if D(t)==1)/sum(1 for t in range(N) if D(t)==1):.2f}'
      f' / 轮2 {sum(len(GC[t] or ()) for t in range(N) if D(t)==2)/sum(1 for t in range(N) if D(t)==2):.2f}'
      f' / 轮3+ {sum(len(GC[t] or ()) for t in range(N) if D(t)==3)/sum(1 for t in range(N) if D(t)==3):.2f}'
      f'   (首轮 {sum(len(GC[t] or ()) for t in range(N) if D(t)==0)/sum(1 for t in range(N) if D(t)==0):.2f})')
# 同深度内:历史长度与对错(e057 首轮池)
TR = {}
for l in open('src/runs/e120_e057_fp_embed/traces.jsonl', encoding='utf-8'):
    t = json.loads(l); TR[(str(t['dialog_id']), t['turn_id'])] = t
key = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
print('\ne057 首轮池:同深度内,把"上一轮答对"的轮按本对话历史长度分成短/长两半,比较本轮正确率')
for d in (2, 3):
    idx = [t for t in range(N) if D(t) == d and ts('e120_e057_fp_embed', t - 1)]
    L = {}
    for t in idx:
        did, j = str(R[t]['dialog_id']), R[t]['turn_id']
        L[t] = sum(len(TR[(did, k)]['response'] or '') for k in range(j) if (did, k) in TR)
    srt = sorted(idx, key=lambda t: L[t]); h = len(srt) // 2
    a = 100 * sum(ts('e120_e057_fp_embed', t) for t in srt[:h]) / h; b = 100 * sum(ts('e120_e057_fp_embed', t) for t in srt[h:]) / (len(srt) - h)
    print(f'  {"轮2" if d==2 else "轮3+"}:短历史一半 {a:.1f}%(历史 ≤{L[srt[h-1]]} 字符) vs 长历史一半 {b:.1f}%')
