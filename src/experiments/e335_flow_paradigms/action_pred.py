#!/usr/bin/env python3
"""e335 用户第 3 点(零 GPU,train 留库):推理时能否从问句预测当前追问的动作标签(gold 上一轮→本轮 AST 差分)。
预测器:(a) 现役词面 4 例动作多数;(b) 词面前 30 动作多数;(c) bge 对话对向量全库前 k 近邻动作多数(跨操作桶);(d) classify_op 桶内动作多数(先验)。
同时报：若按预测动作重排(词面前 30 中动作 = 预测者优先),4 例中动作与 gold 一致的比例(对照现役 / 神谕)。用法:action_pred.py <sparc|cosql>"""
import os, sys, json
import numpy as np
from collections import Counter
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.argv += []
ds = sys.argv[1]
sys.path[:0] = ['.', 'src', 'src/experiments/e326_cosql_train_mirror', 'src/experiments/e335_flow_paradigms']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import mtsql.planning.transition as TR
from slot_swap import labeled
import importlib.util
spec = importlib.util.spec_from_file_location('dr', 'src/experiments/e335_flow_paradigms/diag_retr.py')
src = open('src/experiments/e335_flow_paradigms/diag_retr.py').read()
ns = {'exp': __import__('sqlglot').exp, 'sqlglot': __import__('sqlglot')}; exec(src[src.index('def nrm('):src.index('TOK = lambda')], ns)
action = ns['action']
ix = TR.TransitionIndex(ds)
T = labeled(ds, [{'sparc': 'e216_e055fp_firstA', 'cosql': 'e326t_e055fp_lesson'}[ds]] * 8, {'sparc': 'e335ng_st', 'cosql': 'e335ng_ct'}[ds])
Q = {(str(t['did']), int(t['tid'])): t['q'] for t in T}; G = {(str(t['did']), int(t['tid'])): t['gold'] for t in T}
# 全库转移(跨桶)+ 动作 + 库 + 向量
E = ix._load_embeddings(); bdb = ix._db_lists()[0]
ALL = []; VEC = []
for op, items in ix.buckets.items():
    M = E['train'].get(op) if E else None
    for k, e in enumerate(items):
        ALL.append((op, bdb[op][k], action(e['prev_sql'], e['cur_sql']), e)); VEC.append(M[k] if M is not None else None)
V = np.stack(VEC); ACT = [a[2] for a in ALL]; DB = [a[1] for a in ALL]
opprior = {op: Counter(a[2] for a in ALL if a[0] == op).most_common(1)[0][0] for op in ix.buckets}
S = Counter(); n = 0; C = Counter()
for t in T:
    j = int(t['tid'])
    if j == 0: continue
    d = str(t['did']); q, pq = t['q'], Q[(d, j - 1)]; ga = action(G[(d, j - 1)], t['gold'])
    if ga == 'NA': continue
    TR._TLS.exclude_db = t['db']; n += 1; C[ga] += 1
    l4 = ix.retrieve(q, 4, prev_q=pq); l30 = ix.retrieve(q, 30, prev_q=pq)
    a4 = Counter(action(e['prev_sql'], e['cur_sql']) for e in l4).most_common(1)[0][0] if l4 else 'NA'
    a30 = Counter(action(e['prev_sql'], e['cur_sql']) for e in l30).most_common(1)[0][0] if l30 else 'NA'
    qv = ix._qvec(TR.pair_key(pq, q))
    if qv is not None:
        s = V @ np.asarray(qv, dtype='float32'); o = [i for i in np.argsort(-s)[:200] if DB[i] != t['db']][:15]
        ak = Counter(ACT[i] for i in o).most_common(1)[0][0]
    else: ak = 'NA'
    ap = opprior.get(TR.classify_op(q), 'NA')
    S['a 词面4例多数'] += a4 == ga; S['b 词面30例多数'] += a30 == ga; S['c bge 全库15近邻'] += ak == ga; S['d 操作桶先验'] += ap == ga
    S['现役 4 例含 gold 动作'] += any(action(e['prev_sql'], e['cur_sql']) == ga for e in l4)
    acts30 = [action(e['prev_sql'], e['cur_sql']) for e in l30]
    top = [a for a, _ in Counter(acts30).most_common(4)]                 # 覆盖式：词面前 30 中最常见的 4 种动作各取名次最高的一例
    pick = [next(i for i in range(len(l30)) if acts30[i] == a) for a in top]
    pick += [i for i in range(len(l30)) if i not in pick][:4 - len(pick)]
    S['覆盖式(前30 最常见4动作各1例) 含 gold 动作'] += any(acts30[i] == ga for i in pick)
    S['覆盖式 问句名次均值'] += sum(pick) / max(1, len(pick)) / 100
    for nm, pa in (('按 c 预测重排', ak), ('按 gold 动作重排(神谕)', ga)):
        r = sorted(range(len(l30)), key=lambda i: (action(l30[i]['prev_sql'], l30[i]['cur_sql']) != pa, i))[:4]
        S[nm + ' 4 例含 gold 动作'] += any(action(l30[i]['prev_sql'], l30[i]['cur_sql']) == ga for i in r)
TR._TLS.exclude_db = None
print(f'######## {ds} train 追问 {n} 轮;gold 动作分布 {dict(C.most_common())};多数类基线 {100 * C.most_common(1)[0][1] / n:.1f}%')
for k, v in S.items(): print(f'  {k:28s} {100 * v / n:.1f}%')
