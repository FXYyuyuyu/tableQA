#!/usr/bin/env python3
"""e335 用户 11-04 第 2 点(零 GPU):追问轮示例检索改造的离线评估。检索键只用推理时可得的信息(问句、上一问、本链自己的上一轮 SQL),
gold 只用来打分。代理指标(e335 demo_prox:增益集中在"有骨架同 gold 的示例"层):
  命中率 = 4 例中有骨架与 gold 相同者的轮比例;结构近度 = 4 例与 gold 骨架词元 Jaccard 的最大值均值;问句近度 = 与当前问句词 Jaccard 均值。
检索变体(都在 classify_op 同操作桶内，与现役一致;train 同库排除):
  L   现役：词面重叠(当前问 ∪ 上一问)
  E   语义:bge 对话对向量 (上一问 [SEP] 当前问)
  ES  语义前 30 → 按"示例上一轮 SQL 骨架 vs 本链上一轮 SQL 骨架"词元 Jaccard 重排(转移结构匹配：同样的起点 + 同样的改法)
  ET  语义前 30 → 按"表关联拓扑"重排：上一轮 SQL 的表数、连接数、嵌套/集合/分组 与本链上一轮一致的个数
  LS  词面前 30 → 同 ES 重排
上一轮 SQL 用 subgoal_th 链自己的预测(现实口径),另报 gold 上一轮(上界口径)。用法:retr_eval.py <sparc|cosql> <train|dev>"""
import os, sys, re, json
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.path[:0] = ['.', 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import mtsql.planning.transition as TR
import sqlglot
from sqlglot import exp
ds, sp = sys.argv[1], sys.argv[2]
ix = TR.TransitionIndex(ds)
if sp == 'train':
    sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
    from slot_swap import labeled
    T = labeled(ds, ['e216_e055fp_firstA' if ds == 'sparc' else 'e326t_e055fp_lesson'] * 8, 'e335ng_st' if ds == 'sparc' else 'e335ng_ct')
    run = {'sparc': 'e335s_subgoal_th', 'cosql': 'e335t_subgoal_th'}[ds]
else:
    T = json.load(open(f'src/experiments/e273_select_train/cache_dev_{"e329cr" if ds == "cosql" else "e329sr"}.json'))
    run = {'sparc': 'e335sd_subgoal_th', 'cosql': 'e335cd_subgoal_th'}[ds]
PRED = {(str(t['dialog_id']), int(t['turn_id'])): t['pred_sql'] or '' for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
TOK = lambda s: set(re.findall(r'[a-z_]+|[<>=!]+|\(|\)|\*', (s or '').lower()))
J = lambda a, b: len(a & b) / max(1, len(a | b))
qt = lambda s: set(re.findall(r'[a-z0-9]+', (s or '').lower()))
_SK = {}


def sk(s):
    if s not in _SK: _SK[s] = TR.skeletonize(s)
    return _SK[s]


_TP = {}


def topo(s):
    if s not in _TP:
        try:
            a = sqlglot.parse_one((s or '').replace('"', "'"), read='sqlite')
            _TP[s] = (len({t.name.lower() for t in a.find_all(exp.Table)}), len(list(a.find_all(exp.Join))), len(list(a.find_all(exp.Select))) > 1,
                      bool(a.find(exp.Union, exp.Intersect, exp.Except)), bool(a.find(exp.Group)), bool(a.find(exp.Order)), bool(a.find(exp.Where)))
        except Exception: _TP[s] = None
    return _TP[s]


def rerank(pool, prev, key):
    if key == 'struct':
        r = TOK(sk(prev)); f = lambda e: J(r, TOK(sk(e.get('prev_sql') or '')))
    else:
        r = topo(prev); f = lambda e: (sum(x == y for x, y in zip(r, topo(e.get('prev_sql') or '') or ())) if r else 0)
    o = sorted(range(len(pool)), key=lambda i: (-f(pool[i]), i))
    return [pool[i] for i in o[:4]]


qs = {}
GP = {}
for t in T: qs[(str(t['did']), int(t['tid']))] = t['q']; GP[(str(t['did']), int(t['tid']))] = t['gold']
V = {v: dict(hit=0, sj=0.0, qj=0.0) for v in ('L', 'E', 'ES', 'ET', 'LS', 'ES*')}
n = 0
for t in T:
    j = int(t['tid'])
    if j == 0: continue
    d = str(t['did']); q = t['q']; pq = qs[(d, j - 1)]
    TR._TLS.exclude_db = t['db'] if sp == 'train' else None
    prev = PRED.get((d, j - 1), '')
    L30 = ix.retrieve(q, 30, prev_q=pq); E30 = ix.retrieve(q, 30, prev_q=pq, embed=True) or L30
    R = {'L': L30[:4], 'E': E30[:4], 'ES': rerank(E30, prev, 'struct'), 'ET': rerank(E30, prev, 'topo'), 'LS': rerank(L30, prev, 'struct')}
    R['ES*'] = rerank(E30, GP[(d, j - 1)], 'struct')
    g = sk(t['gold']); gt = TOK(g); n += 1
    for v, ex in R.items():
        V[v]['hit'] += any(sk(e['cur_sql']) == g for e in ex)
        V[v]['sj'] += max([J(gt, TOK(sk(e['cur_sql']))) for e in ex] or [0])
        V[v]['qj'] += sum(J(qt(q), qt(e['cur_q'])) for e in ex) / max(1, len(ex))
TR._TLS.exclude_db = None
print(f'######## {ds} {sp} 追问 {n} 轮', flush=True)
for v, r in V.items():
    print(f'  {v:4s} 命中率 {100 * r["hit"] / n:.1f} | 结构近度 {r["sj"] / n:.3f} | 问句近度 {r["qj"] / n:.3f}', flush=True)
