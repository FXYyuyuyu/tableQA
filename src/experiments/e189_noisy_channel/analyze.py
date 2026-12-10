#!/usr/bin/env python3
"""e189 J5:反向似然分在争议轮上能否区分正解组。用法:python analyze.py train|dev [V g δ](dev 只跑 train 定下的一组)"""
import json, sys
import numpy as np
from collections import defaultdict


def auc(pos, neg):
    if not pos or not neg: return None
    return np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])


def main():
    split = sys.argv[1]
    R = defaultdict(list)
    fn = f'src/experiments/e189_noisy_channel/scores_{split}_v2.jsonl'
    if not __import__('os').path.exists(fn): fn = fn.replace('_v2', '')
    for l in open(fn, encoding='utf-8'):
        r = json.loads(l)
        if r['s0'] is None or r.get('s2', 0) is None: continue
        R[tuple(r['key'])].append(r)
    n_all = {'train': 1233, 'dev': 1203}[split]
    print(f'## {split}:争议轮 {len(R)}')
    for V in [v for v in ('s0', 's1', 's2') if v in next(iter(R.values()))[0]]:
        pairs = defaultdict(list)                       # 轮内(正解组分 − 错组分),按层
        top = vote = 0; nt = 0
        for k, gs in R.items():
            if not any(g['ok'] for g in gs) or all(g['ok'] for g in gs): continue
            nt += 1
            best = max(gs, key=lambda g: g[V]); top += best['ok']
            w = max(gs, key=lambda g: g['votes']); vote += w['ok']
            for p in gs:
                if not p['ok']: continue
                for q in gs:
                    if q['ok']: continue
                    d = p[V] - q[V]
                    pairs['全部'].append(d)
                    pairs['同票' if p['votes'] == q['votes'] else ('正解组票少' if p['votes'] < q['votes'] else '正解组票多')].append(d)
                    if max(g['votes'] for g in gs) <= 4: pairs['低票层(最大组≤4)'].append(d)
                    if k[1] == 0: pairs['首轮'].append(d)
                    else: pairs['追问'].append(d)
        print(f'  {V}:有正有误的争议轮 {nt}:取反向分最高组 对 {top} / 数票 对 {vote}')
        for a, ds in pairs.items():
            print(f'     {a:<14} 对数 {len(ds):>4}  AUC {np.mean([(d > 0) + 0.5 * (d == 0) for d in ds]):.3f}')
    # 组合规则:票差 ≤ g 且反向分领先 > δ → 改选
    grid = [(V, g, d) for V in [v for v in ('s0', 's1', 's2') if v in next(iter(R.values()))[0]] for g in (1, 2) for d in (0, 1, 2, 4, 8)] if len(sys.argv) < 5 else \
           [(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))]
    for V, g, d in grid:
        w = l = fire = 0
        for k, gs in R.items():
            order_ = sorted(gs, key=lambda x: -x['votes'])
            win = order_[0]                                   # 平票时按文件顺序(池顺序)近似数票
            alts = [x for x in order_[1:] if win['votes'] - x['votes'] <= g and x[V] - win[V] > d]
            if not alts: continue
            new = max(alts, key=lambda x: x[V]); fire += 1
            w += new['ok'] and not win['ok']; l += win['ok'] and not new['ok']
        print(f'   {V} 票差≤{g} 领先>{d:<3}:开火 {fire:>3} 改对 {w:>3} / 改错 {l:>3}  净 {w-l:+d}({100*(w-l)/n_all:+.2f}pp)')


if __name__ == '__main__':
    main()
