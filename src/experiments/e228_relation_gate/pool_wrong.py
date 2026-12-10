#!/usr/bin/env python3
"""e228:部署池 e224sboth 在 dev 上答错的轮(H1b 后 TS)——有链答对(选择)/ 无链答对(生成)× 首轮 / 追问 × gold 关系类型;
追问再拆:上一轮池选答案是否正确(级联)。"""
import json, os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e158_calibration_hints', 'src/experiments/e163_first_error', 'src/experiments/e228_relation_gate', 'src/experiments/e221_follow_lesson']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from h1_rule import rewrite as h1b
from first_error import ts
from j5 import rel
from concurrent.futures import ProcessPoolExecutor
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
def load(p):
    lines = [l.rstrip('\n') for l in open(p, encoding='utf-8')]; it = iter(lines); out = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): out.append(next(it))
    return [h1b(s, r['question'], True) or s for s, r in zip(out, R)]
sq = load('src/experiments/e224_follow_context/out/pred_e224sboth_X.sql')
with ProcessPoolExecutor(16) as ex: pool = list(ex.map(ts, [(s, r['gold'], r['db_id']) for s, r in zip(sq, R)], chunksize=8))
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
P = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
idx = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
C = Counter(); RC = Counter()
for t, r in enumerate(R):
    if pool[t]: continue
    any_ok = any(CH[c]['ts'].get(str(t), False) for c in P)
    kind = '有链答对' if any_ok else '无链答对'
    if r['turn_id'] == 0: C[('首轮', kind)] += 1; continue
    prev = idx[(str(r['dialog_id']), r['turn_id'] - 1)]
    casc = '上一轮池对' if pool[prev] else '上一轮池错(级联)'
    C[('追问·' + casc, kind)] += 1
    g = rel(R[prev]['gold'], r['gold'])
    if pool[prev]: RC[(g, kind)] += 1
n = len(R); w = sum(C.values())
print(f'池 e224sboth dev 逐轮 TS {100*sum(pool)/n:.2f};答错 {w} 轮')
for k, v in sorted(C.items()): print(f'   {k[0]:<18} {k[1]}  {v:>4}({100*v/n:.1f}pp)')
print('上一轮池对的追问错轮 × gold 关系:')
for g in sorted({k[0] for k in RC}, key=str):
    print(f'   {str(g):<13} 有链答对 {RC[(g, "有链答对")]:>3} / 无链答对 {RC[(g, "无链答对")]:>3}')
print('\n### 上一轮池对、本轮无链答对的 nest / setop 样例')
for t, r in enumerate(R):
    if pool[t] or r['turn_id'] == 0: continue
    prev = idx[(str(r['dialog_id']), r['turn_id'] - 1)]
    if not pool[prev] or any(CH[c]['ts'].get(str(t), False) for c in P): continue
    g = rel(R[prev]['gold'], r['gold'])
    if g in ('nest', 'setop'):
        print(f'[{g}] 上一问:{R[prev]["question"]}\n   上一轮 gold:{R[prev]["gold"]}\n   本问:{r["question"]}\n   gold:{r["gold"]}\n   池选:{sq[t]}')
