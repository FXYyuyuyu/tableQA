#!/usr/bin/env python3
"""e081 step 32 (Q5): a TRIGGERED second-stage check instead of a global one.

Global LLM pairwise loses (63.66 vs 67.01) because it wins 16 turns and loses 29. But its raw
pairwise accuracy on consistently-decided pairs is 68.7%, and every one of its 16 wins lands on a
turn the rule got wrong. So the whole question is the TRIGGER. Candidate triggers, all computable
WITHOUT gold at deploy time:
  T1 cluster near-tie      (top-two size gap)
  T2 LLM self-consistency  (per-turn flip rate - the judge disagrees with itself under order swap)
  T3 LLM margin            (Copeland win margin between best and the rule's pick)
  T4 combinations
Cost is reported as the fraction of turns that would need the extra call.
"""
import json, sys
from collections import Counter

L = [json.loads(l) for l in open('src/experiments/e081_contrastive/llm_pairwise_cross.jsonl',
                                 encoding='utf-8')]
NALL = 1203
base_all = 70.16          # naive over all 1203 turns
# turns NOT in L keep the rule's answer, so only these 388 can change
cur_ok = sum(x['cur_ts'] for x in L)


def stats(x):
    s = sorted(x['sizes'], reverse=True)
    gap = (s[0] - s[1]) if len(s) > 1 else 99
    tot = x['flips'] + x['decided']
    consist = x['decided'] / max(tot, 1)
    w = x['wins']
    wb = w.get(str(x['best']), 0); wc = w.get(str(x['cur']), 0)
    return gap, consist, wb - wc


print(f'=== 触发式二级校验({len(L)} 个跨簇轮,规则基线 {100*cur_ok/len(L):.2f}%)===')
print(f'  {"触发条件":40s} {"触发":>5s} {"占全量":>7s} {"赢":>4s} {"输":>4s} {"净":>5s} {"ΔQM-TS全量":>11s}')
rows = []
for gapmax in [99, 2, 1, 0]:
    for cmin in [0.0, 0.3, 0.5, 0.7, 1.0]:
        for mmin in [0, 1, 2]:
            fire = w = l = 0
            for x in L:
                g, c, m = stats(x)
                if g > gapmax or c < cmin or m < mmin: continue
                if x['best'] == x['cur']: continue
                fire += 1
                w += (x['best_ts'] and not x['cur_ts'])
                l += (x['cur_ts'] and not x['best_ts'])
            rows.append((w - l, gapmax, cmin, mmin, fire, w, l))
rows.sort(reverse=True)
seen = set()
for net, gapmax, cmin, mmin, fire, w, l in rows[:14]:
    key = (fire, w, l)
    if key in seen: continue
    seen.add(key)
    nm = f'gap<={gapmax if gapmax<99 else "∞"}, 一致性>={cmin:.1f}, margin>={mmin}'
    print(f'  {nm:40s} {fire:5d} {100*fire/NALL:6.1f}% {w:4d} {l:4d} {net:+5d} '
          f'{100*net/NALL:+11.2f}')

print('\n=== 逐条件的单独判别力(触发子集内 LLM 覆盖率与精度)===')
for nm, f in [('全部改判', lambda g, c, m: True),
              ('一致性 >=0.5', lambda g, c, m: c >= 0.5),
              ('一致性 =1.0(全对一致)', lambda g, c, m: c >= 1.0),
              ('margin >=2', lambda g, c, m: m >= 2),
              ('一致性=1.0 且 margin>=2', lambda g, c, m: c >= 1.0 and m >= 2),
              ('gap<=2 且 一致性>=0.5', lambda g, c, m: g <= 2 and c >= 0.5)]:
    fire = w = l = same = 0
    for x in L:
        g, c, m = stats(x)
        if not f(g, c, m): continue
        if x['best'] == x['cur']: same += 1; continue
        fire += 1
        w += (x['best_ts'] and not x['cur_ts']); l += (x['cur_ts'] and not x['best_ts'])
    prec = w / max(w + l, 1)
    print(f'  {nm:26s} 改判 {fire:3d} 轮  赢{w:3d}/输{l:3d}  改判精度 {100*prec:.1f}%  '
          f'(另有 {same} 轮 LLM 与规则一致)')
print('\n  参考:随机改判的期望精度 ≈ 规则错误率;要有净收益,改判精度须 >50%')
