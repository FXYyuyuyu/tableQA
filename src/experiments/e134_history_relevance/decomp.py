#!/usr/bin/env python3
"""e134-1:不条件化地看深度衰减 —— 把 P(本轮对) 拆成"上游状态构成"与"两个条件概率",
再问:历史缩减改变的是哪一项?(用户指出只看"上一轮对"会漏掉错误历史的影响)"""
import json
from collections import defaultdict
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
D = lambda t: min(R[t]['turn_id'], 3)
ROUTES = [('原版 全历史', 'e120_e057_fp_embed'), ('只给最近一轮', 'e133a_e057fp_win1'),
          ('保留近轮推理·更早去think', 'e130a_e057fp_keeplast1'), ('整段去 think', 'e129b_e057fp_nothinkhist'),
          ('压缩状态块', 'e129d_e057fp_state')]
print('e057 首轮池:逐深度的**原始**正确率(不条件化)')
print(f'{"历史处理":<24}{"首轮":>8}{"轮1":>8}{"轮2":>8}{"轮3+":>8}{"全量":>8}')
for nm, k in ROUTES:
    row = [100 * sum(ts(k, t) for t in range(N) if D(t) == d) / sum(1 for t in range(N) if D(t) == d) for d in range(4)]
    print(f'{nm:<26}' + ''.join(f'{x:>8.2f}' for x in row) + f'{100*sum(ts(k,t) for t in range(N))/N:>8.2f}')
print('\n分解:P(本轮对) = P(上一轮对)·P(对|上一轮对) + P(上一轮错)·P(对|上一轮错)')
print(f'{"历史处理":<24}{"深度":>6}{"P(上轮对)":>10}{"P(对|上轮对)":>13}{"P(对|上轮错)":>13}{"实际":>8}')
for nm, k in ROUTES[:2]:
    for d in (1, 2, 3):
        idx = [t for t in range(N) if D(t) == d]
        pc = [t for t in idx if ts(k, t - 1)]; pw = [t for t in idx if not ts(k, t - 1)]
        a = 100 * len(pc) / len(idx); b = 100 * sum(ts(k, t) for t in pc) / max(len(pc), 1)
        c = 100 * sum(ts(k, t) for t in pw) / max(len(pw), 1)
        print(f'{nm if d==1 else "":<26}{("轮"+str(d) if d<3 else "轮3+"):>6}{a:>10.1f}{b:>13.1f}{c:>13.1f}{100*sum(ts(k,t) for t in idx)/len(idx):>8.1f}')
print('\n反事实:若各深度的"上一轮对"比例都维持轮1 的水平,两个条件概率不变,则各深度正确率将是:')
for nm, k in ROUTES[:2]:
    idx1 = [t for t in range(N) if D(t) == 1]
    share1 = sum(1 for t in idx1 if ts(k, t - 1)) / len(idx1)
    out = []
    for d in (1, 2, 3):
        idx = [t for t in range(N) if D(t) == d]
        pc = [t for t in idx if ts(k, t - 1)]; pw = [t for t in idx if not ts(k, t - 1)]
        b = sum(ts(k, t) for t in pc) / max(len(pc), 1); c = sum(ts(k, t) for t in pw) / max(len(pw), 1)
        real = sum(ts(k, t) for t in idx) / len(idx)
        out.append((100 * (share1 * b + (1 - share1) * c), 100 * real))
    print(f'  {nm:<24}' + '  '.join(f'轮{d if d<3 else "3+"}: 反事实 {a:.1f} / 实际 {r:.1f}' for d, (a, r) in zip((1, 2, 3), out)))
