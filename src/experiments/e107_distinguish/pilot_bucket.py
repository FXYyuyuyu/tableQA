#!/usr/bin/env python3
"""e107 试点 V1 事后探索性分析(不改门槛):按胜出簇票数分桶,看小实例判案在哪里赚、在哪里亏。

判官判准大致固定(X 团间约 70%),盈亏线却随"数票原本有多可靠"变化:胜团票数越多,数票越常是对的,改判越容易亏。
"""
import json, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e105_vote_refine'))
from common import NT, TS, OLD8B, pick

recs = {}
for l in open(os.path.join(HERE, 'judge_small_records.jsonl'), encoding='utf-8'):
    r = json.loads(l)
    recs[(r['t'], r['kind'])] = r

stat = defaultdict(lambda: defaultdict(int))
for (t, kind), r in recs.items():
    k, best, g = pick(OLD8B, t)
    size = len(g[best])
    sw = r['o1'] == 'B' and r['o2'] == 'A'
    tw, tr = bool(TS[r['w']][t]), bool(TS[r['r']][t])
    key = (kind[:1], size)
    s = stat[key]
    s['pairs'] += 1
    s['vote_ok'] += tw
    s['dec'] += tw != tr
    s['dis_right'] += (not tw) and tr                      # 异议方才对:判官改判能赚
    s['switch'] += sw
    s['win'] += sw and tr and not tw
    s['loss'] += sw and tw and not tr
    if tw != tr and (sw or r['o1'] == 'A' and r['o2'] == 'B'):
        s['dcons'] += 1; s['dcorrect'] += sw == tr

print('类型 | 胜团票数 | 成对 | 数票已对 | 对错不同 | 其中异议方对 | 盈亏线 p* | 改判 | 赢/输 | 净 | 决定性对判准')
for kind in ('X', 'R'):
    tot = defaultdict(int)
    for size in range(1, 7):
        s = stat.get((kind, size))
        if not s:
            continue
        n1, n2 = s['dis_right'], s['dec'] - s['dis_right']
        pstar = 100 * n2 / (n1 + n2) if n1 + n2 else float('nan')
        acc = 100 * s['dcorrect'] / s['dcons'] if s['dcons'] else float('nan')
        print(f'  {kind} | {size} | {s["pairs"]} | {s["vote_ok"]} | {s["dec"]} | {n1} | {pstar:.0f}% | {s["switch"]} | '
              f'{s["win"]}/{s["loss"]} | {s["win"] - s["loss"]:+d} | {acc:.0f}%(n={s["dcons"]})')
        for x in s:
            tot[x] += s[x]
    print(f'  {kind} 合计 | — | {tot["pairs"]} | {tot["vote_ok"]} | {tot["dec"]} | {tot["dis_right"]} | — | {tot["switch"]} | '
          f'{tot["win"]}/{tot["loss"]} | {tot["win"] - tot["loss"]:+d} | {100 * tot["dcorrect"] / max(tot["dcons"], 1):.0f}%(n={tot["dcons"]})')
print(f'(净值以轮计,1 轮 = {100 / NT:.3f}pp;X 与 R 同轮都改判时部署取 X,此处分开统计)')
