#!/usr/bin/env python3
"""e221 第 3 点(零 GPU):与库无关的追问结构经验。只看"本链上一轮答对"的追问轮(排除级联),
每个成分的改动类别(保留 / 增加 / 删除 / 替换 / 扩展 / 部分):gold 改动(上一轮 gold → 本轮 gold)vs 模型改动(本链上一轮 → 本轮)。
报:各成分改动判断的混淆(gold 类 → 模型类),train / dev 两划分是否同一模式;以及本轮答错时,错误是否可由"改动类别判断错"解释。"""
import json, os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from diag import comps, labels

def cls(p, q, setlike):
    if setlike:
        if p == q: return 'keep' if p else '-'
        if not p: return 'add'
        if not q: return 'drop'
        if p < q: return 'extend'
        if q < p: return 'shrink'
        return 'partial' if p & q else 'replace'
    if p == q: return 'keep' if p else '-'
    if not p: return 'add'
    if not q: return 'drop'
    return 'replace'

C5 = (('SEL', 1), ('FROM', 1), ('WHERE', 1), ('GROUP', 1), ('ORDER', 0), ('NEST', 0))
RUNS = {'train': 'e216_e055fp_firstA', 'dev': 'e215d_e055fp_lessonfirst'}
for split, run in RUNS.items():
    la, _ = labels(split)
    T = {(str(t['dialog_id']), int(t['turn_id'])): t for t in (json.loads(l) for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'))}
    conf = defaultdict(Counter); n = nw = expl = 0
    for (d, j), t in T.items():
        if j == 0 or (d, j - 1) not in T: continue
        if not la((d, j - 1)): continue                     # 只看本链上一轮答对
        P, Pg, G, M = comps(T[(d, j - 1)]['pred_sql']), comps(T[(d, j - 1)]['gold']), comps(t['gold']), comps(t['pred_sql'])
        if not (P and Pg and G and M): continue
        n += 1; ok = la((d, j))
        if ok: continue
        nw += 1; wrongcls = False
        for c, s in C5:
            g, m = cls(Pg[c], G[c], s), cls(P[c], M[c], s)
            if g != m: conf[c][(g, m)] += 1; wrongcls = True
        expl += wrongcls
    print(f'## {split}:上一轮答对的追问 {n} 轮,本轮答错 {nw}({100*nw/n:.1f}%);其中至少一个成分改动类别判断错 {expl}({100*expl/max(nw,1):.0f}%)')
    for c, _ in C5:
        tot = sum(conf[c].values())
        print(f'   {c:<6} {tot:>4} 次:' + ' / '.join(f'{g}→{m} {v}' for (g, m), v in conf[c].most_common(5)))
