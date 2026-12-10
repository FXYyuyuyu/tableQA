#!/usr/bin/env python3
"""e335 用户 11-04 第 1/3/4 点(零 GPU,train):为什么"上一轮 SQL 骨架重排"(LS,_cs)比词面检索(_dm)单链追问更差;
对话动作标签(由 gold 上一轮→本轮 AST 差分得到)与"修改型 / 独立型"追问二分，能否解释何时骨架匹配有益、何时问题相似有益。
只比两链上一轮预测 SQL 相同的追问轮(历史相同 ⇒ 差别只来自示例)。
  动作标签(主标签按优先级):INDEP 独立新查询(表集不相交)> SETNEST 新增集合 / 嵌套 > JOIN 表集变化 > GROUP > AGG 聚合变化 > ORDER
  > ADDF 加过滤 > DELF 删过滤 > CHGF 改过滤 > PROJ 只改投影 > SAME。二分:INDEP = 独立型，其余 = 修改型。
  示例的动作 = 该示例 gold prev_sql→cur_sql 的同一标签;"动作一致" = 4 例中有与当前轮 gold 动作相同者(按主标签)。
输出：分层(修改 / 独立 × 新旧示例动作一致与否)的 dm、cs 单链正确率;"骨架命中但变坏"抽样;示例 SQL 自身执行情况。
用法:diag_retr.py <sparc|cosql>  (输出 diag_retr_<ds>.log 与抽样 diag_retr_<ds>_samples.txt)"""
import os, sys, re, json, random
from collections import Counter, defaultdict
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.path[:0] = ['.', 'src', 'src/experiments/e326_cosql_train_mirror']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import mtsql.planning.transition as TR
from slot_swap import S, labeled
import sqlglot
from sqlglot import exp
ds = sys.argv[1]; pre = {'sparc': 'e335s_', 'cosql': 'e335t_'}[ds]
OUT = 'src/experiments/e335_flow_paradigms'
ix = TR.TransitionIndex(ds)


def lab(run): return labeled(ds, [run] * 8, 'e334_' + run)


L = {v: lab(pre + 'subgoal_' + v) for v in ('th', 'dm', 'cs')}
T = L['dm']
RAW = {v: {(str(t['dialog_id']), int(t['turn_id'])): t['pred_sql'] or '' for t in map(json.loads, open(f'src/runs/{pre}subgoal_{v}/traces.jsonl'))} for v in ('dm', 'cs')}
OK = {v: [t['cands'][0]['ok'] for t in L[v]] for v in L}
PRED = {v: [t['cands'][0]['sql'] for t in L[v]] for v in L}
Q = {(str(t['did']), int(t['tid'])): t['q'] for t in T}; G = {(str(t['did']), int(t['tid'])): t['gold'] for t in T}


def nrm(e):
    e = e.copy()
    for c in e.find_all(exp.Column): c.set('table', None)
    return e.sql(dialect='sqlite').lower()


_F = {}


def feats(sql):
    if sql in _F: return _F[sql]
    try:
        a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
        sel = a if isinstance(a, exp.Select) else (a.find(exp.Select) or a)
        w = sel.args.get('where')
        conj = set()
        if w: conj = {nrm(c) for c in (w.this.flatten() if isinstance(w.this, exp.And) else [w.this])}
        f = dict(tabs=frozenset(t.name.lower() for t in a.find_all(exp.Table)), where=conj,
                 proj=frozenset(nrm(e) for e in sel.expressions), agg=frozenset(type(x).__name__ for e in sel.expressions for x in e.find_all(exp.AggFunc)),
                 group=bool(sel.args.get('group')) and nrm(sel.args['group']), order=(bool(sel.args.get('order')) and nrm(sel.args['order'])) or None,
                 limit=bool(sel.args.get('limit')), setop=isinstance(a, (exp.Union, exp.Intersect, exp.Except)), nest=len(list(a.find_all(exp.Select))) > 1)
    except Exception: f = None
    _F[sql] = f; return f


def action(prev, cur):
    p, c = feats(prev), feats(cur)
    if p is None or c is None: return 'NA'
    if not (p['tabs'] & c['tabs']): return 'INDEP'
    if (c['setop'] and not p['setop']) or (c['nest'] and not p['nest']): return 'SETNEST'
    if p['tabs'] != c['tabs']: return 'JOIN'
    if p['group'] != c['group']: return 'GROUP'
    if p['agg'] != c['agg']: return 'AGG'
    if p['order'] != c['order'] or p['limit'] != c['limit']: return 'ORDER'
    if p['where'] != c['where']:
        if c['where'] > p['where']: return 'ADDF'
        if c['where'] < p['where']: return 'DELF'
        return 'CHGF'
    if p['proj'] != c['proj']: return 'PROJ'
    return 'SAME'


TOK = lambda s: set(re.findall(r'[a-z_]+|[<>=!]+|\(|\)|\*', (s or '').lower()))
J = lambda a, b: len(a & b) / max(1, len(a | b))
qt = lambda s: set(re.findall(r'[a-z0-9]+', (s or '').lower()))
_SK = {}


def sk(s):
    if s not in _SK: _SK[s] = TR.skeletonize(s)
    return _SK[s]


def ls(q, pq, prev):
    ex = ix.retrieve(q, 30, prev_q=pq); r = TOK(sk(prev)) if prev else set()
    if not r: return ex[:4]
    o = sorted(range(len(ex)), key=lambda i: (-J(r, TOK(sk(ex[i].get('prev_sql') or ''))), i)); return [ex[i] for i in o[:4]]


def runs(sql, db):
    try:
        e = S.executor.run(sql or '', db); return 'err' if e.status != 'ok' else ('empty' if not e.rows else 'ok')
    except Exception: return 'err'


R = []
for i, t in enumerate(T):
    j = int(t['tid'])
    if j == 0: continue
    d = str(t['did']); k = (d, j - 1)
    if RAW['dm'].get(k, '').strip() != RAW['cs'].get(k, '').strip(): continue   # 历史不同 → 排除
    TR._TLS.exclude_db = t['db']
    q, pq = t['q'], Q[k]
    old = ix.retrieve(q, 4, prev_q=pq); new = ls(q, pq, RAW['cs'][k])
    ga = action(G[k], t['gold']); g = sk(t['gold'])
    rec = dict(i=i, ga=ga, op=TR.classify_op(q), ok_dm=OK['dm'][i], ok_cs=OK['cs'][i], ok_th=OK['th'][i])
    for nm, ex in (('old', old), ('new', new)):
        acts = [action(e.get('prev_sql') or '', e['cur_sql']) for e in ex]
        rec[nm] = dict(hit=any(sk(e['cur_sql']) == g for e in ex), am=ga in acts, acts=acts, qj=sum(J(qt(q), qt(e['cur_q'])) for e in ex) / max(1, len(ex)),
                       ex=ex, same=sum(e in old for e in ex) if nm == 'new' else 4)
    R.append(rec)
TR._TLS.exclude_db = None
f = open(f'{OUT}/diag_retr_{ds}.log', 'w')


def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); f.write(s + '\n')


def line(nm, idx):
    n = max(1, len(idx)); w = sum(R[k]['ok_cs'] and not R[k]['ok_dm'] for k in idx); l = sum(R[k]['ok_dm'] and not R[k]['ok_cs'] for k in idx)
    wd = sum(R[k]['ok_dm'] and not R[k]['ok_th'] for k in idx); ld = sum(R[k]['ok_th'] and not R[k]['ok_dm'] for k in idx)
    P(f'  {nm:28s} n={len(idx):4d} | th {100 * sum(R[k]["ok_th"] for k in idx) / n:5.1f} dm {100 * sum(R[k]["ok_dm"] for k in idx) / n:5.1f} cs {100 * sum(R[k]["ok_cs"] for k in idx) / n:5.1f}'
      f' | 示例增益 dm−th {wd}/{ld}({100 * (wd - ld) / n:+.1f}) | 骨架重排 cs−dm {w}/{l}({100 * (w - l) / n:+.1f})')


A = list(range(len(R)))
P(f'######## {ds} train 追问(两链历史相同)n={len(R)};新示例与旧示例重合 {sum(r["new"]["same"] for r in R) / max(1, len(R)):.2f}/4')
P(f'  命中率 旧 {100 * sum(r["old"]["hit"] for r in R) / len(R):.1f} → 新 {100 * sum(r["new"]["hit"] for r in R) / len(R):.1f};'
  f'动作一致率 旧 {100 * sum(r["old"]["am"] for r in R) / len(R):.1f} → 新 {100 * sum(r["new"]["am"] for r in R) / len(R):.1f};'
  f'问句近度 旧 {sum(r["old"]["qj"] for r in R) / len(R):.3f} → 新 {sum(r["new"]["qj"] for r in R) / len(R):.3f}')
P('A. 总体'); line('全部', A)
P('B. 当前轮 gold 动作(修改型 / 独立型)')
line('独立型 INDEP', [k for k in A if R[k]['ga'] == 'INDEP']); line('修改型(其余)', [k for k in A if R[k]['ga'] not in ('INDEP', 'NA')])
for a, n in Counter(R[k]['ga'] for k in A).most_common(): line(f'  动作 {a}', [k for k in A if R[k]['ga'] == a])
P('C. 新示例相对旧示例：骨架命中 / 动作一致 的变化')
for nm, key in (('骨架命中', 'hit'), ('动作一致', 'am')):
    for o in (0, 1):
        for nw in (0, 1):
            line(f'{nm} 旧{"有" if o else "无"}→新{"有" if nw else "无"}', [k for k in A if R[k]['old'][key] == o and R[k]['new'][key] == nw])
P('D. 示例增益(dm−th)何时有：旧示例 动作一致 × 问句近度')
qm = sorted(r['old']['qj'] for r in R)[len(R) // 2]
for am in (1, 0):
    for hi in (1, 0):
        line(f'动作{"一致" if am else "不一致"} 问句近度{"高" if hi else "低"}', [k for k in A if R[k]['old']['am'] == am and (R[k]['old']['qj'] >= qm) == hi])
P(f'E. 修改型 / 独立型 × 新示例动作一致')
for ind in (0, 1):
    for am in (1, 0):
        line(f'{"独立" if ind else "修改"}型 新示例动作{"一致" if am else "不一致"}', [k for k in A if (R[k]['ga'] == 'INDEP') == ind and R[k]['new']['am'] == am])
P('F. 问句能否预测修改 / 独立(classify_op 桶 vs gold 二分)')
for op, n in Counter(R[k]['op'] for k in A).most_common():
    idx = [k for k in A if R[k]['op'] == op]
    P(f'  {op:10s} n={n:4d} 独立型比例 {100 * sum(R[k]["ga"] == "INDEP" for k in idx) / n:.1f}%')
# 示例改法与当前意图冲突：新示例动作分布 vs 当前 gold 动作
P('G. 新旧示例的动作分布(全部 4 例)与当前 gold 动作分布')
P('  gold :', dict(Counter(r['ga'] for r in R).most_common()))
P('  旧   :', dict(Counter(a for r in R for a in r['old']['acts']).most_common()))
P('  新   :', dict(Counter(a for r in R for a in r['new']['acts']).most_common()))
# 抽样：新骨架命中、旧未命中、cs 错 dm 对
random.seed(0)
smp = [r for r in R if r['new']['hit'] and not r['old']['hit'] and r['ok_dm'] and not r['ok_cs']]
smp2 = [r for r in R if r['ok_dm'] and not r['ok_cs']]
P(f'H. 骨架命中但变坏 {len(smp)} 轮(cs 变坏共 {len(smp2)} 轮)')
with open(f'{OUT}/diag_retr_{ds}_samples.txt', 'w') as g:
    for r in random.sample(smp, min(12, len(smp))) + [None] + random.sample(smp2, min(8, len(smp2))):
        if r is None: g.write('\n================ 其余 cs 变坏样本 ================\n'); continue
        t = T[r['i']]; k = (str(t['did']), int(t['tid']) - 1)
        g.write(f"\n#### [{t['db']}] 动作 {r['ga']} op {r['op']}\n上一问: {Q[k]}\n上一轮预测: {RAW['cs'][k]}\n当前问: {t['q']}\ngold: {t['gold']}\n"
                f"dm(对): {PRED['dm'][r['i']]}\ncs(错): {PRED['cs'][r['i']]}\n")
        for nm in ('old', 'new'):
            g.write(f'-- {nm} 示例(动作 {r[nm]["acts"]})\n')
            for e in r[nm]['ex']: g.write(f"   Q0: {e['prev_q']} | S0: {e['prev_sql']}\n   Q1: {e['cur_q']} | S1: {e['cur_sql']}\n")
