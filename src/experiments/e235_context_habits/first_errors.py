#!/usr/bin/env python3
"""e235 首轮剩余错误解剖(e215d e055fp 首轮答错的轮):AST 差异成分分类 + 池内是否有链答对 + 样例。"""
import json, os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from diag import comps
import sqlglot
from sqlglot import exp
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
P = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
T = {(t['dialog_id'], t['turn_id']): t for t in map(json.loads, open('src/runs/e215d_e055fp_lessonfirst/traces.jsonl'))}
def lits(s):
    try: return sorted(l.this.lower() for l in sqlglot.parse_one((s or '').replace('"', "'"), read='sqlite').find_all(exp.Literal))
    except Exception: return None
def classify(g, p):
    G, M = comps(g), comps(p)
    if not G or not M: return '无法解析', []
    diff = [c for c in G if G[c] != M[c]]
    if not diff: return '结构相同(行序/取值大小写/判对口径)', diff
    if diff == ['SEL']: return '仅投影不同', diff
    if set(diff) <= {'WHERE'} and len(G['WHERE']) == len(M['WHERE']) and lits(g) != lits(p): return '仅取值不同', diff
    if 'SETOP' in diff or 'NEST' in diff: return '嵌套/集合结构不同', diff
    if 'FROM' in diff: return '表/连接不同', diff
    if set(diff) & {'GROUP', 'HAVING', 'ORDER', 'LIMIT'}: return '分组/排序/取前不同', diff
    if 'WHERE' in diff: return '条件不同', diff
    return '其他', diff
C = Counter(); S = defaultdict(list)
for t, r in enumerate(R):
    if r['turn_id'] != 0 or CH[P[0]]['ts'].get(str(t)): continue
    pred = T[(str(r['dialog_id']), 0)]['pred_sql']
    k, diff = classify(r['gold'], pred)
    some = any(CH[c]['ts'].get(str(t)) for c in P[1:])
    C[(k, '池有链对' if some else '全池错')] += 1; S[k].append((r['question'], r['gold'], pred, some, r['db_id']))
n = sum(C.values())
print(f'e055fp(首轮经验)dev 首轮答错 {n} 轮:')
for k in sorted({x[0] for x in C}, key=lambda k: -(C[(k, "池有链对")] + C[(k, "全池错")])):
    print(f'   {k:<22} {C[(k, "池有链对")] + C[(k, "全池错")]:>3}(池有链对 {C[(k, "池有链对")]} / 全池错 {C[(k, "全池错")]})')
json.dump({k: v for k, v in S.items()}, open('src/experiments/e235_context_habits/first_errors.json', 'w'), ensure_ascii=False, indent=0)
