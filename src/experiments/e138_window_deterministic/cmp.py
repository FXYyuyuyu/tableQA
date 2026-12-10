#!/usr/bin/env python3
"""e138 配对比较:全历史 vs 只给最近一轮(确定性引擎)。"""
import json
import numpy as np
from collections import defaultdict
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
A, B = 'e138a_full_hist', 'e138b_win1'
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
DLG = defaultdict(list)
for t, r in enumerate(R): DLG[str(r['dialog_id'])].append(t)
D = lambda t: min(R[t]['turn_id'], 3)
print(f'{"":<22}{"全量":>8}{"首轮":>8}{"轮1":>8}{"轮2":>8}{"轮3+":>8}{"IM-TS":>8}')
for nm, k in (('全历史', A), ('只给最近一轮', B)):
    row = [100 * sum(ts(k, t) for t in range(N)) / N] + \
          [100 * sum(ts(k, t) for t in range(N) if D(t) == d) / sum(1 for t in range(N) if D(t) == d) for d in range(4)]
    im = 100 * sum(all(ts(k, t) for t in v) for v in DLG.values()) / len(DLG)
    print(f'{nm:<24}' + ''.join(f'{x:>8.2f}' for x in row) + f'{im:>8.2f}')
w = sum(1 for t in range(N) if ts(B, t) and not ts(A, t)); l = sum(1 for t in range(N) if ts(A, t) and not ts(B, t))
chi = (abs(w - l) - 1) ** 2 / max(w + l, 1)
keys = sorted(DLG)
va = np.array([[ts(A, t) for t in DLG[k]] for k in keys], dtype=object)
rng = np.random.default_rng(0); ds = []
for _ in range(4000):
    idx = rng.integers(0, len(keys), len(keys))
    ta = sum(sum(ts(A, t) for t in DLG[keys[i]]) for i in idx); tb = sum(sum(ts(B, t) for t in DLG[keys[i]]) for i in idx)
    n = sum(len(DLG[keys[i]]) for i in idx); ds.append(100 * (tb - ta) / n)
ds = np.array(ds)
d = 100 * (sum(ts(B, t) for t in range(N)) - sum(ts(A, t) for t in range(N))) / N
print(f'\nΔQM-TS(只给最近一轮 − 全历史)= {d:+.2f}')
print(f'  赢 {w} / 输 {l}  McNemar χ²={chi:.2f}')
print(f'  按对话 bootstrap 95%CI [{np.percentile(ds,2.5):+.2f}, {np.percentile(ds,97.5):+.2f}]  P(Δ>0)={100*(ds>0).mean():.1f}%')
print(f'  提交 SQL 不同的轮:{sum(1 for t in range(N) if (CH[A]["sql"].get(str(t)) or "") != (CH[B]["sql"].get(str(t)) or ""))}')
print(f'  首轮输出是否逐字一致(确定性自检):'
      f'{all((CH[A]["sql"].get(str(t)) or "")==(CH[B]["sql"].get(str(t)) or "") for t in range(N) if R[t]["turn_id"]==0)}')
