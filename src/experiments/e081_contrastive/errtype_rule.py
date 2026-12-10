#!/usr/bin/env python3
"""错误定型 → 条件化簇内规则(e024 遗产里唯一没接过的部分)。

e024 的 S3:给定该轮答错,预测**错在哪一类**(dev AUC 聚合 0.917 / 投影 0.812)。
它是**轮级**预测,不能选候选;但可以决定"这一轮该用哪条簇内规则"。
现簇内规则固定为:列名多数票 → 形式规则(SIGN 向量打破平局),
而**列名多数票本质就是一条投影规则** —— 若该轮被定型为聚合类错误,它未必最优。

全部在 train 上学:
  1. 5 个 train run(同 2771 轮)构成**5 候选训练池**,用于学簇内规则
  2. 错误定型分类器在 train 上训(特征无 gold)
  3. 在 train 上按预测类型分档,学每档最优的形式规则符号向量
  4. 一并搬到 dev(20 库,零 dev gold)
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
sys.path.insert(0, 'src/experiments/e024_error_mining')
from t2sql import executor
from t2sql.genutil import ex_correct
from mtsql.common import bootstrap_paths, dataset_dir
bootstrap_paths()
from mtsql.data.loader import load_dialogues
from mtsql.evaluation.official import _parse_im
from util.example import Example
_sv = sys.argv; sys.argv = ['mine.py']
from mine import edit_classes  # noqa
sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc'); TSUP = train_join_support('sparc', SCH); FS = {}
def rep(sql, db):
    if db not in FS: FS[db] = full_support(db, SCH[db], TSUP)
    s1, _, _ = repair_join(sql, SCH[db], FS[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
    return s2 or sql
OUT = 'src/experiments/e081_contrastive'
Q_CUES = ['how many', 'what is', 'which', 'name', 'list', 'show', 'count', 'average',
          'total', 'maximum', 'minimum', 'order', 'group', 'all', 'each']
def sqlstate(s):
    t = ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
    return dict(tables=re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)', t),
                sel_star=bool(re.search(r'select\s+\*', t)),
                agg=bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', t)),
                npred=len(re.split(r'\band\b|\bor\b', t.split(' where ')[-1])) if ' where ' in t else 0,
                group_by=bool(re.search(r'\bgroup by\b', t)),
                order_by=bool(re.search(r'\border by\b', t)))
def tfeat(question, turn_id, sql, n_rows, ncol, okexec):
    q = (question or '').lower(); st = sqlstate(sql)
    return [int(c in q) for c in Q_CUES] + [
        min(len(q.split()), 30)/30, min(turn_id, 5)/5, int(turn_id == 0),
        min(len(st['tables']), 4)/4, int(st['sel_star']), int(st['agg']),
        min(st['npred'], 4)/4, int(st['group_by']), int(st['order_by']),
        int(not okexec), int(okexec and n_rows == 0), min(n_rows, 100)/100,
        int(okexec and n_rows == 1), int(okexec and ncol == 1), int(okexec and ncol >= 3)]
# ---------- train 5 候选池 ----------
TRUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020',
         'e038c_train_e005', 'e031_e014_train']
TP = defaultdict(dict)
META = {}
for rn in TRUNS:
    p = f'src/runs/{rn}/traces.jsonl'
    if not os.path.exists(p): continue
    for l in open(p, encoding='utf-8'):
        if l.strip():
            t = json.loads(l)
            if not t.get('pred_sql'): continue
            k = (str(t['dialog_id']), t['turn_id'])
            TP[k][rn] = t['pred_sql']
            META[k] = (t['question'], t['turn_id'], t['gold'], t['db_id'])
keys = [k for k in TP if len(TP[k]) == len(TRUNS)]
print(f'train 5 候选齐全的轮次 {len(keys)}')
def wtr(k):
    q, ti, g, db = META[k]
    out = []
    for rn in TRUNS:
        s = TP[k][rn]
        e = executor.run(s, db)
        ok = e.status == 'ok'
        eg = executor.run(g, db)
        corr = ok and eg.status == 'ok' and sorted(e.rows) == sorted(eg.rows) \
            and len(e.columns) == len(eg.columns)
        out.append((s, corr, (tuple(sorted(e.rows)), len(e.columns)) if ok and e.rows
                    else (((), tuple(c.lower() for c in e.columns)) if ok else None),
                    tuple(c.lower() for c in e.columns) if ok else None,
                    tfeat(q, ti, s, e.n_rows if ok else 0, len(e.columns) if ok else 0, ok)))
    cls = edit_classes(TP[k][TRUNS[0]], g)
    return k, out, cls
with ProcessPoolExecutor(max_workers=20) as ex:
    TR = {k: (o, c) for k, o, c in ex.map(wtr, keys, chunksize=32)}
CLS = ['E_projection', 'E_aggregate', 'E_predicate_col', 'E_join_tables', 'E_group']
print('train 错误类分布:' + ', '.join(
    f'{c} {sum(1 for k in TR if c in TR[k][1])}' for c in CLS))
# ---------- 错误定型分类器(train 上训) ----------
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
Xt = np.array([TR[k][0][0][4] for k in keys], float)
CLFS = {}
print('\n=== 错误定型分类器(train 内 5 折,特征无 gold)===')
from sklearn.model_selection import cross_val_predict
for c in CLS:
    y = np.array([int(c in TR[k][1]) for k in keys])
    if y.sum() < 40: continue
    m = LogisticRegression(max_iter=2000)
    pr = cross_val_predict(m, Xt, y, cv=5, method='predict_proba')[:, 1]
    print(f'  {c:18s} 正例 {int(y.sum()):5d}  折内 AUC {roc_auc_score(y, pr):.3f}')
    CLFS[c] = LogisticRegression(max_iter=2000).fit(Xt, y)
# ---------- 在 train 上学每一档的最优形式规则 ----------
SIGN0 = np.array([-1, 1, 1, -1, -1, 1], float)
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def pick_train(k, sign):
    o = TR[k][0]
    g = defaultdict(list)
    for i, (s, corr, sig, cols, f) in enumerate(o):
        if sig is not None: g[sig].append(i)
    if not g: return o[0][1]
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) >= 2:
        cc = Counter(o[i][3] for i in mem if o[i][3] is not None)
        if cc:
            t = max(cc.items(), key=lambda kv: kv[1])[0]
            mem = [i for i in mem if o[i][3] == t] or mem
    return o[max(mem, key=lambda i: (float(sign @ form(o[i][0])), -i))][1]
# 候选符号向量:在 base 上做单分量翻转
CANDS = {'base': SIGN0}
for j, nm in enumerate(['子查询', 'DISTINCT', 'join>=2', 'GROUP BY', '聚合', 'T1别名']):
    v = SIGN0.copy(); v[j] = -v[j]; CANDS[f'翻转{nm}'] = v
    v2 = SIGN0.copy(); v2[j] = 0.0; CANDS[f'置零{nm}'] = v2
print('\n=== train 上:按预测错误类型分档,各档最优符号向量 ===')
PT = {c: CLFS[c].predict_proba(Xt)[:, 1] for c in CLFS}
BEST = {}
print(f'  {"档":24s} {"轮数":>5s} {"base":>7s} {"最优":>7s} {"提升":>6s}  最优向量')
for c in CLFS:
    for lab, m in ((f'{c} 高', PT[c] >= np.quantile(PT[c], 0.75)),):
        idx = [keys[i] for i in np.where(m)[0]]
        if len(idx) < 80: continue
        sc = {nm: np.mean([pick_train(k, v) for k in idx]) for nm, v in CANDS.items()}
        bn = max(sc, key=sc.get)
        print(f'  {lab:24s} {len(idx):5d} {100*sc["base"]:7.2f} {100*sc[bn]:7.2f} '
              f'{100*(sc[bn]-sc["base"]):+6.2f}  {bn}')
        if sc[bn] - sc['base'] > 0.005: BEST[c] = (CANDS[bn], bn, np.quantile(PT[c], 0.75))
print(f'  ⇒ train 上确认有增益的档:{list(BEST) or "无"}')
# ---------- 搬到 dev ----------
R = [json.loads(l) for l in open(f'{OUT}/cache.jsonl', encoding='utf-8')]
N = len(R); SQ = [[c['sql'] for c in r['cands']] for r in R]
TS = np.array([[c['ts'] for c in r['cands']] for r in R], int)
_E = {}
def exq(sql, db):
    kk = (db, sql)
    if kk not in _E:
        e = executor.run(sql or '', db)
        _E[kk] = None if e.status != 'ok' else \
            dict(sig=((tuple(sorted(e.rows)), len(e.columns)) if e.rows
                      else ((), tuple(c.lower() for c in e.columns))),
                 cols=tuple(c.lower() for c in e.columns), n=len(e.rows), ncol=len(e.columns))
    return _E[kk]
Xd = np.zeros((N, Xt.shape[1]))
for q, r in enumerate(R):
    e = exq(SQ[q][0], r['db_id'])
    Xd[q] = tfeat(r['question'], r['turn_id'], SQ[q][0], e['n'] if e else 0,
                  e['ncol'] if e else 0, e is not None)
PD = {c: CLFS[c].predict_proba(Xd)[:, 1] for c in CLFS}
def stage2(mem, q, sign):
    if len(mem) < 2: return min(mem)
    cc = Counter(exq(SQ[q][i], R[q]['db_id'])['cols'] for i in mem if exq(SQ[q][i], R[q]['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if exq(SQ[q][i], R[q]['db_id'])
               and exq(SQ[q][i], R[q]['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(sign @ form(SQ[q][i])), -i))
def run(cond):
    out = []
    for q in range(N):
        g = defaultdict(list)
        for i in range(8):
            e = exq(SQ[q][i], R[q]['db_id'])
            if e is not None: g[e['sig']].append(i)
        if not g: out.append(TS[q][0]); continue
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        sign = SIGN0
        if cond:
            for c, (v, nm, thr) in BEST.items():
                if PD[c][q] >= thr: sign = v; break
        out.append(TS[q][stage2(mem, q, sign)])
    return np.array(out, int)
b = run(False); v = run(True)
w = int(((v == 1) & (b == 0)).sum()); l = int(((v == 0) & (b == 1)).sum())
print(f'\n=== dev 端到端 ===')
print(f'  固定形式规则(基线)   QM-TS {100*b.mean():.2f}')
print(f'  按预测错误类型条件化  QM-TS {100*v.mean():.2f} '
      f'(Δ{100*(v.mean()-b.mean()):+.2f}) 赢{w}/输{l} χ²={(w-l)**2/max(w+l,1):.2f}')
if BEST:
    for c, (vv, nm, thr) in BEST.items():
        fired = int((PD[c] >= thr).sum())
        print(f'    {c}: 阈值 {thr:.3f},dev 触发 {fired} 轮,用 {nm}')
