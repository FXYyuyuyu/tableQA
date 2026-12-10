#!/usr/bin/env python3
"""e081 step 4: does INTER-TURN contrastive evidence exist?

Idea the candidate-vs-candidate graph misses: candidates at turn t are not i.i.d. draws, they are
CONTINUATIONS of the turn t-1 answer. For a follow-up of a given operation type, the relation
between a candidate's result set and the PREVIOUS answer's result set is predictable:
  filter/refine  -> rows should shrink (subset)
  add column     -> rows align, columns grow
  new entity     -> may be unrelated
So relation(prev_result, cand_result) conditioned on classify_op(cur_q) is deterministic,
gold-free, causal evidence that NO single-turn selector can access.

Measures whether that relation separates TS-correct from TS-wrong candidates.
"""
import json, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql import executor
from mtsql.planning.transition import classify_op

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
by = defaultdict(dict)
for r in R: by[r['dialog_id']][r['turn_id']] = r

_ec = {}
def rows(sql, db):
    k = (db, sql)
    if k not in _ec:
        ex = executor.run(sql or '', db)
        _ec[k] = (frozenset(ex.rows), len(ex.columns)) if ex.status == 'ok' else None
    return _ec[k]

def rel(prev, cur):
    if prev is None or cur is None: return 'na'
    pr, pc = prev; cr, cc = cur
    if not pr or not cr: return 'empty'
    if pr == cr: return 'equal'
    if cr < pr: return 'subset'
    if pr < cr: return 'superset'
    return 'disjoint' if not (pr & cr) else 'overlap'

# stat[op][relation] = [n_correct, n_total]
stat = defaultdict(lambda: defaultdict(lambda: [0, 0]))
allrel = defaultdict(lambda: [0, 0])
n_eval = 0
for d, turns in by.items():
    for ti in sorted(turns):
        if ti == 0: continue
        r = turns[ti]; p = turns.get(ti - 1)
        if p is None: continue
        db = r['db_id']
        prev = rows(p['cands'][p['pick']]['sql'], db)      # causal: previous STACK pick
        op = classify_op(r['question'])
        for c in r['cands']:
            rl = rel(prev, rows(c['sql'], db))
            stat[op][rl][0] += c['ts']; stat[op][rl][1] += 1
            allrel[rl][0] += c['ts']; allrel[rl][1] += 1
        n_eval += 1

print(f'=== 跨轮结果关系 vs 候选正确率 ({n_eval} 个 follow-up 轮 x 8 候选) ===')
print(f'  {"关系":10s} {"候选正确率":>10s} {"样本":>8s}')
base = sum(v[0] for v in allrel.values())/max(sum(v[1] for v in allrel.values()),1)
for rl, (ok, n) in sorted(allrel.items(), key=lambda x: -x[1][1]):
    if n < 30: continue
    print(f'  {rl:10s} {100*ok/n:9.1f}% {n:8d}   (基线 {100*base:.1f}%, 提升 {100*(ok/n-base):+.1f})')

print(f'\n=== 按操作类型分层(仅样本>=40 的格子) ===')
for op in sorted(stat, key=lambda o: -sum(v[1] for v in stat[o].values())):
    tot = sum(v[1] for v in stat[op].values())
    if tot < 100: continue
    ob = sum(v[0] for v in stat[op].values())/tot
    print(f'  --- op={op}  (n={tot}, 该 op 候选正确率 {100*ob:.1f}%) ---')
    for rl, (ok, n) in sorted(stat[op].items(), key=lambda x: -x[1][1]):
        if n < 40: continue
        print(f'      {rl:10s} {100*ok/n:6.1f}%  n={n:5d}   Δ{100*(ok/n-ob):+6.1f}')
