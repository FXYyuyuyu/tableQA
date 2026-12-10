#!/usr/bin/env python3
"""e148-4 诊断:实例是否真把顶团/次团分开、是否忠实(有簇与 gold 一致),在"干净子集"上重算判准。"""
import json, os, sys
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
norm = lambda v: (tuple(v[0]), tuple(map(tuple, v[1])))
INST = {json.loads(l)['t']: json.loads(l) for l in open(f'{HERE}/kway_inst.jsonl', encoding='utf-8')}
for mode, f in (('k 选一', 'kway_judge.jsonl'), ('二选一', 'kway_judge_top2.jsonl')):
    J = {json.loads(l)['t']: json.loads(l) for l in open(f'{HERE}/{f}', encoding='utf-8')}
    same12 = [t for t in INST if len(INST[t]['views']) > 1 and norm(INST[t]['views'][0]) == norm(INST[t]['views'][1])]
    faith = [t for t in INST if any(INST[t]['eq_gold'])]
    clean = [t for t in INST if t not in set(same12) and t in set(faith)]
    print(f'\n== {mode} ==  实例 {len(INST)};顶/次团在实例上**未分开** {len(same12)};忠实(有簇=gold) {len(faith)};干净子集 {len(clean)}')
    for nm, ks in (('全部实例', list(INST)), ('干净子集', clean)):
        dec = [t for t in ks if t in J]
        cons = [t for t in dec if J[t]['choice'] is not None]
        base = sum(INST[t]['eq_gold'][0] for t in dec) / max(len(dec), 1)
        after = sum(INST[t]['eq_gold'][J[t]['choice'] if J[t]['choice'] is not None else 0] for t in dec) / max(len(dec), 1)
        cb = sum(INST[t]['eq_gold'][0] for t in cons) / max(len(cons), 1)
        ca = sum(INST[t]['eq_gold'][J[t]['choice']] for t in cons) / max(len(cons), 1)
        print(f'   {nm:<8} n={len(dec):>3}  实例上顶团对 {100*base:5.1f}% → 判官后 {100*after:5.1f}% ({100*(after-base):+5.1f}pp)'
              f' | 两序一致 {len(cons):>3} 轮:基线 {100*cb:5.1f}% → {100*ca:5.1f}% ({100*(ca-cb):+5.1f}pp)')
    # 表层偏置检查:判官是否偏好行数少 / 位置靠前的答案
    picks = [(t, J[t]['choice']) for t in INST if t in J and J[t]['choice'] is not None]
    nrow = lambda t, i: len(INST[t]['views'][i][1])
    fewer = sum(nrow(t, c) < min(nrow(t, i) for i in range(len(INST[t]['views'])) if i != c) for t, c in picks if len(INST[t]['views']) > 1)
    print(f'   表层偏置:两序一致的 {len(picks)} 轮中,选了**行数严格最少**那张 {fewer}({100*fewer/max(len(picks),1):.0f}%);'
          f'选位置 {dict(sorted(Counter(c for _, c in picks).items()))}')
