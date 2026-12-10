#!/usr/bin/env python3
"""把 e024 的监督错误检测器接到当前的剪枝 / 两阶段选择上。

e024 训了一个"可观测输入 → 该轮答错"的逻辑回归(20 维,无 gold),
train AUC 0.766 / **dev AUC 0.711**,是本项目第一个 >0.5 的触发器。
但它当时只被用作**重生成触发器**(e025,修复端失败),**从未接到选择端**。

⚠️ 必须先验证的疑点:那个 0.711 是**全局 AUC**(跨所有轮次),而选择是**轮内**问题。
全局 AUC 可能只是在预测"这道题难",而不是"这个候选错"。
同一轮的 8 个候选共享题目难度 ⇒ 难度信号在轮内会被抵消。
所以本脚本同时报**全局 AUC** 与**轮内配对 AUC**,后者才决定它能不能用于选择。

三种用法:
  A 轮内排序     直接按预测错误概率给候选排序(最纯粹的选择端用法)
  B 簇级加权     簇分 = Σ(1 − 预测错误概率),替代数人头
  C 剪枝信号     整簇成员的预测错误概率都超过阈值 → 剪掉该簇
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
from t2sql import executor
from t2sql.genutil import ex_correct
_sv = sys.argv; sys.argv = ['repair.py']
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
R = [json.loads(l) for l in open(f'{OUT}/cache.jsonl', encoding='utf-8')]
N = len(R); SQ = [[c['sql'] for c in r['cands']] for r in R]
TS = np.array([[c['ts'] for c in r['cands']] for r in R], int)
NAMES = [c['name'] for c in R[0]['cands']]
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
Q_CUES = ['how many', 'what is', 'which', 'name', 'list', 'show', 'count', 'average',
          'total', 'maximum', 'minimum', 'order', 'group', 'all', 'each']
_E = {}
def exq(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(sig=((tuple(sorted(e.rows)), len(e.columns)) if e.rows
                      else ((), tuple(c.lower() for c in e.columns))),
                 cols=tuple(c.lower() for c in e.columns), n=len(e.rows), st='ok')
    return _E[k]
def sqlstate(s):
    t = ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
    return dict(tables=re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)', t),
                sel_star=bool(re.search(r'select\s+\*', t)),
                agg=bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', t)),
                predicates=re.split(r'\band\b|\bor\b', t.split(' where ')[-1]) if ' where ' in t else [],
                group_by=bool(re.search(r'\bgroup by\b', t)),
                order_by=bool(re.search(r'\border by\b', t)))
FEATN = [f'q:{c}' for c in Q_CUES] + ['q_len', 'turn_pos', 'first_turn', 'n_tables', 'sel_star',
         'has_agg', 'n_preds', 'has_group', 'has_order', 'exec_err', 'exec_empty', 'exec_rows',
         'exec_1row', 'resp_len', 'op_scratch', 'sql_overlap_prev']
def feats(question, turn_id, sql, resp, prev_sql, db):
    q = (question or '').lower(); st = sqlstate(sql); e = exq(sql, db)
    f = [int(c in q) for c in Q_CUES]
    f += [min(len(q.split()), 30)/30, min(turn_id, 5)/5, int(turn_id == 0),
          min(len(st['tables']), 4)/4, int(st['sel_star']), int(st['agg']),
          min(len(st['predicates']), 4)/4, int(st['group_by']), int(st['order_by']),
          int(e is None), int(e is not None and e['n'] == 0),
          min(e['n'] if e else 0, 100)/100, int(e is not None and e['n'] == 1),
          min(len(resp or ''), 8000)/8000,
          int('OPERATION: SCRATCH' in (resp or '') or 'OPERATION:SCRATCH' in (resp or ''))]
    if prev_sql:
        a, b = set((sql or '').lower().split()), set(prev_sql.lower().split())
        f.append(len(a & b) / max(len(a | b), 1))
    else: f.append(0.0)
    return f
# ---------- train 侧训练 ----------
tr = []
for l in open('src/runs/e024_train_mining/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l)
        if t.get('pred_sql'): tr.append(t)
bydlg = defaultdict(list)
for t in tr: bydlg[str(t['dialog_id'])].append(t)
for d in bydlg: bydlg[d].sort(key=lambda x: x['turn_id'])
PREV = {}
for d, v in bydlg.items():
    for k, t in enumerate(v): PREV[(d, t['turn_id'])] = v[k-1]['pred_sql'] if k else ''
def wtr(t):
    db = t['db_id']
    ep = executor.run(t['pred_sql'], db); eg = executor.run(t['gold'], db)
    wrong = not (ep.status == 'ok' and eg.status == 'ok'
                 and sorted(ep.rows) == sorted(eg.rows) and len(ep.columns) == len(eg.columns))
    return (feats(t['question'], t['turn_id'], t['pred_sql'], t.get('response', ''),
                  PREV[(str(t['dialog_id']), t['turn_id'])], db), int(wrong))
with ProcessPoolExecutor(max_workers=20) as ex:
    o = list(ex.map(wtr, tr, chunksize=32))
Xtr = np.array([x[0] for x in o], float); Ytr = np.array([x[1] for x in o], int)
print(f'train 样本 {len(Ytr)},错误率 {100*Ytr.mean():.1f}%')
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
clf = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, Ytr)
print(f'  train AUC {roc_auc_score(Ytr, clf.predict_proba(Xtr)[:,1]):.3f}')
co = sorted(zip(FEATN, clf.coef_[0]), key=lambda x: -abs(x[1]))[:8]
print('  最强特征:' + ', '.join(f'{n} {c:+.2f}' for n, c in co))
# ---------- dev 侧应用 ----------
TRACE = {}
RUNMAP = {'e055_retr_k6': 'e055_retr_k6', 'e054_retrieval': 'e054_retrieval',
          'e056_retr_k8': 'e056_retr_k8', 'e057_retr_embed': 'e057_retr_embed',
          'e005_full_qwen': 'e005_full_qwen', 'e007_mult_qwen': 'e007_mult_qwen',
          'e020_think_iso_retrieval': 'e020_think_iso_retrieval', 'NL_only': 'e043_nlonly_clean'}
for nm, run in RUNMAP.items():
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t.get('response', '')
    TRACE[nm] = d
byq = defaultdict(list)
for q, r in enumerate(R): byq[str(r['dialog_id'])].append(q)
for d in byq: byq[d].sort(key=lambda q: R[q]['turn_id'])
PREVD = {}
for d, v in byq.items():
    for k, q in enumerate(v): PREVD[q] = v[k-1] if k else None
P = np.zeros((N, 8))
for q, r in enumerate(R):
    db = r['db_id']; pq = PREVD[q]
    for i, nm in enumerate(NAMES):
        prev = SQ[pq][i] if pq is not None else ''
        resp = TRACE[nm].get((str(r['dialog_id']), r['turn_id']), '')
        P[q, i] = clf.predict_proba([feats(r['question'], r['turn_id'], SQ[q][i], resp, prev, db)])[0, 1]
W = 1 - TS
print(f'\n=== 关键验证:全局 AUC vs 轮内配对 AUC ===')
print(f'  全局 AUC(所有候选-轮次混在一起)  {roc_auc_score(W.reshape(-1), P.reshape(-1)):.3f}')
num = den = 0
for q in range(N):
    pos = [i for i in range(8) if TS[q][i]]; neg = [i for i in range(8) if not TS[q][i]]
    for a in pos:
        for b in neg:
            den += 1; num += (P[q, a] < P[q, b]) + 0.5*(P[q, a] == P[q, b])
print(f'  **轮内配对 AUC(同一轮内 对 vs 错)**   {num/max(den,1):.3f}  (n={den})')
print(f'  对照:同签名候选数 0.725(现规则唯一强信号);0.5 = 零信息')
# 轮级:预测"这一轮八个候选平均会错多少"
turn_p = P.mean(1); turn_w = W.mean(1)
print(f'  轮级 AUC(预测该轮是否 8 个全错)  '
      f'{roc_auc_score((W.sum(1) == 8).astype(int), turn_p):.3f}')
print(f'  轮级相关(预测均值 vs 实际错误率)  r={np.corrcoef(turn_p, turn_w)[0,1]:+.3f}')
# ---------- 三种用法 ----------
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def stage2(mem, q):
    if len(mem) < 2: return min(mem)
    cc = Counter(exq(SQ[q][i], R[q]['db_id'])['cols'] for i in mem if exq(SQ[q][i], R[q]['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if exq(SQ[q][i], R[q]['db_id'])
               and exq(SQ[q][i], R[q]['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(SQ[q][i])), -i))
def run(mode, thr=0.5):
    out = []
    for q in range(N):
        g = defaultdict(list)
        for i in range(8):
            e = exq(SQ[q][i], R[q]['db_id'])
            if e is not None: g[e['sig']].append(i)
        if not g: out.append(TS[q][0]); continue
        if mode == 'rank':
            live = [i for i in range(8) if exq(SQ[q][i], R[q]['db_id']) is not None] or list(range(8))
            out.append(TS[q][min(live, key=lambda i: (P[q, i], i))]); continue
        if mode == 'base': key = lambda s: (len(g[s]), -min(g[s]))
        elif mode == 'weight': key = lambda s: (sum(1 - P[q, i] for i in g[s]), -min(g[s]))
        elif mode == 'prune':
            cand = [s for s in g if not all(P[q, i] > thr for i in g[s])] or list(g)
            key = lambda s: ((len(g[s]), -min(g[s])) if s in cand else (-1, 0))
        elif mode == 'tie':
            key = lambda s: (len(g[s]), -np.mean([P[q, i] for i in g[s]]), -min(g[s]))
        mem = g[max(g, key=key)]
        out.append(TS[q][stage2(mem, q)])
    return np.array(out, int)
base = run('base')
print(f'\n=== 端到端(基线 {100*base.mean():.2f})===')
print(f'  {"用法":34s} {"QM-TS":>7s} {"Δ":>6s} {"赢/输":>9s}')
for mode, thr, nm in (('rank', 0, 'A 轮内直接按错误概率排序'),
                      ('weight', 0, 'B 簇分 = Σ(1−错误概率)'),
                      ('tie', 0, 'B2 规模优先,并列看错误概率'),
                      ('prune', 0.5, 'C 整簇概率>0.5 则剪'),
                      ('prune', 0.6, 'C 整簇概率>0.6 则剪'),
                      ('prune', 0.7, 'C 整簇概率>0.7 则剪')):
    v = run(mode, thr)
    w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'  {nm:34s} {100*v.mean():7.2f} {100*(v.mean()-base.mean()):+6.2f} '
          f'{w:4d}/{l:<4d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
