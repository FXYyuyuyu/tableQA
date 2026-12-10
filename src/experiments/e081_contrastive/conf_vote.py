#!/usr/bin/env python3
"""补测:置信度加权共识(此前只生成未评测)。

第 35 节测得 e093 的**自报置信度是整个调查里唯一不是 0.5 的置信度信号**
(全局 AUC 0.683 / 同库 0.643 / 同轮深 0.679;校准单调,自报 100 分的 399 轮正确率 85.0%)。
但当时只有一个候选带置信度,单员自评改变不了多数派。现在四个通道都带置信度:
  e093_confidence   = e055 配置(检索 k=6)+ 自报置信度
  e094_conf_nothink = no-think + 自报置信度
  e094_conf_nlonly  = NL-only 历史口径 + 自报置信度
  e094_conf_bge     = bge 向量检索 + 自报置信度
⇒ 可以做干净的对照:**同一个四候选池,普通计票 vs 置信度加权计票**。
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
_SCH = load_schema('sparc'); _TSUP = train_join_support('sparc', _SCH); _FSUP = {}
def repair(sql, db):
    if db not in _FSUP: _FSUP[db] = full_support(db, _SCH[db], _TSUP)
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
    if s2: sql = s2
    return sql
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
KEY = [(r['dialog_id'], r['turn_id']) for r in R]
ARMS = {'C-retr(e055配置)': 'e093_confidence', 'C-nothink': 'e094_conf_nothink',
        'C-nlonly': 'e094_conf_nlonly', 'C-bge': 'e094_conf_bge'}
SQL, CF = {}, {}
for nm, run in ARMS.items():
    d, c = {}, {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l)
            d[(str(t['dialog_id']), t['turn_id'])] = t.get('pred_sql', '') or ''
            c[(str(t['dialog_id']), t['turn_id'])] = t.get('confidence', -1)
    SQL[nm], CF[nm] = d, c
def work(a):
    k, db, gold, nm = a
    raw = SQL[nm].get(k, '')
    try: s = repair(raw, db) if raw else ''
    except Exception: s = raw
    e = executor.run(s or '', db)
    cols = tuple(x.lower() for x in e.columns) if e.status == 'ok' else None
    sig = None if e.status != 'ok' else ((tuple(sorted(e.rows)), len(e.columns)) if e.rows else ((), cols))
    return (s, bool(ex_correct(s, gold, db)) if s else False, sig, cols)
with ProcessPoolExecutor(max_workers=20) as ex:
    res = list(ex.map(work, [(k, r['db_id'], r['gold'], nm) for nm in ARMS for k, r in zip(KEY, R)],
                      chunksize=32))
C = {}; i = 0
for nm in ARMS:
    blk = res[i:i+len(R)]; i += len(R)
    C[nm] = dict(sql=[b[0] for b in blk], ts=np.array([b[1] for b in blk], int),
                 sig=[b[2] for b in blk], cols=[b[3] for b in blk],
                 cf=np.array([CF[nm][k] for k in KEY], float))
print('=== 四个带置信度的候选 ===')
print(f'  {"候选":20s} {"TS":>6s} {"置信度均值":>9s} {"轮内AUC(自身对/错)":>18s}')
for nm in ARMS:
    cf, ok = C[nm]['cf'], C[nm]['ts']
    pos, neg = cf[ok == 1], cf[ok == 0]
    auc = sum((a > b) + 0.5*(a == b) for a in pos for b in neg) / max(len(pos)*len(neg), 1)
    print(f'  {nm:20s} {100*ok.mean():6.2f} {cf.mean():9.1f} {auc:18.3f}')
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
P = list(ARMS)
def run(wf, tie_conf=False):
    out = np.zeros(len(R), int)
    for q in range(len(R)):
        g = defaultdict(list)
        for pi, nm in enumerate(P):
            if C[nm]['sig'][q] is not None: g[C[nm]['sig'][q]].append(pi)
        if not g: out[q] = C[P[0]]['ts'][q]; continue
        sc = lambda s: (sum(wf(P[pi], q) for pi in g[s]), -min(g[s]))
        mem = g[max(g, key=sc)]
        if len(mem) >= 2:
            cc = Counter(C[P[pi]]['cols'][q] for pi in mem if C[P[pi]]['cols'][q] is not None)
            if cc:
                t = max(cc.items(), key=lambda kv: kv[1])[0]
                m2 = [pi for pi in mem if C[P[pi]]['cols'][q] == t]
                if m2: mem = m2
            if tie_conf and len(mem) > 1:
                mem = [max(mem, key=lambda pi: (C[P[pi]]['cf'][q], -pi))]
            best = max(mem, key=lambda pi: (float(SIGN @ form(C[P[pi]]['sql'][q])), -pi))
        else: best = min(mem)
        out[q] = C[P[best]]['ts'][q]
    return out
plain = run(lambda nm, q: 1.0)
print(f'\n=== 同一个四候选池:普通计票 vs 置信度加权 ===')
print(f'  {"计票方式":34s} {"QM-TS":>7s} {"Δ":>6s} {"赢/输":>9s}')
CFGS = [('普通计票(每人一票,对照)', lambda nm, q: 1.0, False),
        ('线性加权 w = conf/100', lambda nm, q: C[nm]['cf'][q] / 100.0, False),
        ('平方加权 w = (conf/100)²', lambda nm, q: (C[nm]['cf'][q] / 100.0) ** 2, False),
        ('指数加权 w = (conf/100)⁴', lambda nm, q: (C[nm]['cf'][q] / 100.0) ** 4, False),
        ('阈值:conf≥95 计 1 票,否则 0.5', lambda nm, q: 1.0 if C[nm]['cf'][q] >= 95 else 0.5, False),
        ('阈值:conf=100 计 1 票,否则 0.5', lambda nm, q: 1.0 if C[nm]['cf'][q] >= 100 else 0.5, False),
        ('普通计票 + 置信度打破簇内平局', lambda nm, q: 1.0, True),
        ('线性加权 + 置信度打破簇内平局',
         lambda nm, q: C[nm]['cf'][q] / 100.0, True)]
for nm, wf, tc in CFGS:
    v = run(wf, tc)
    w = int(((v == 1) & (plain == 0)).sum()); l = int(((v == 0) & (plain == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'  {nm:34s} {100*v.mean():7.2f} {100*(v.mean()-plain.mean()):+6.2f} '
          f'{w:4d}/{l:<4d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
# 单调性:最高置信度的候选直接取
print(f'\n=== 对照:直接取置信度最高的候选(不看共识)===')
v = np.array([C[max(P, key=lambda nm: C[nm]['cf'][q])]['ts'][q] for q in range(len(R))], int)
print(f'  取 argmax(conf)          QM-TS {100*v.mean():6.2f}(普通计票 {100*plain.mean():.2f})')
best_single = max(P, key=lambda nm: C[nm]['ts'].mean())
print(f'  最强单候选 {best_single}   QM-TS {100*C[best_single]["ts"].mean():6.2f}')
print(f'  四候选 oracle            {100*np.mean([any(C[nm]["ts"][q] for nm in P) for q in range(len(R))]):6.2f}')

# ================= 自助检验 + 放大到八候选池 =================
print('\n' + '=' * 76)
print('自助检验(逐对话 2000 次)')
print('=' * 76)
DID = np.array([int(r['dialog_id']) for r in R]); uniq = sorted(set(DID.tolist()))
rng = np.random.RandomState(0)
def boot(v, b):
    d = v - b; byd = defaultdict(list)
    for q in range(len(R)): byd[DID[q]].append(d[q])
    o = []
    for _ in range(2000):
        smp = rng.choice(uniq, len(uniq), replace=True)
        o.append(100 * sum(sum(byd[x]) for x in smp) / max(sum(len(byd[x]) for x in smp), 1))
    o = np.array(o)
    return np.percentile(o, 2.5), np.percentile(o, 97.5), (o > 0).mean()
print(f'  {"计票方式":30s} {"Δ":>6s} {"95%CI":>16s} {"P(Δ>0)":>7s}')
for nm, wf, tc in CFGS[1:6]:
    v = run(wf, tc)
    lo, hi, p = boot(v, plain)
    print(f'  {nm:30s} {100*(v.mean()-plain.mean()):+6.2f} [{lo:+5.2f},{hi:+5.2f}] {100*p:6.1f}%')

print('\n' + '=' * 76)
print('放大到八候选池:把 4 个带置信度的版本换进部署池,其余 4 个权重固定 1.0')
print('=' * 76)
NAMES = [c['name'] for c in R[0]['cands']]
SWAP = {'e055_retr_k6': 'C-retr(e055配置)', 'e005_full_qwen': 'C-nothink',
        'NL_only': 'C-nlonly', 'e057_retr_embed': 'C-bge'}
_EX = {}
def exq(sql, db):
    k = (db, sql)
    if k not in _EX:
        e = executor.run(sql or '', db)
        _EX[k] = None if e.status != 'ok' else \
            (((tuple(sorted(e.rows)), len(e.columns)) if e.rows
              else ((), tuple(c.lower() for c in e.columns))), tuple(c.lower() for c in e.columns))
    return _EX[k]
def build(swap_in):
    """返回 [(sql, ts, conf_or_None)] × 8。"""
    pools = []
    for q in range(len(R)):
        row = []
        for j, nm in enumerate(NAMES):
            if swap_in and nm in SWAP:
                a = SWAP[nm]
                row.append((C[a]['sql'][q], C[a]['ts'][q], C[a]['cf'][q]))
            else:
                row.append((R[q]['cands'][j]['sql'], R[q]['cands'][j]['ts'], None))
        pools.append(row)
    return pools
def run8(pools, use_conf, power=1.0, thresh=None):
    out = np.zeros(len(R), int)
    for q in range(len(R)):
        row = pools[q]
        g = defaultdict(list)
        for i, (sql, _, _) in enumerate(row):
            e = exq(sql, R[q]['db_id'])
            if e is not None: g[e[0]].append(i)
        if not g: out[q] = row[0][1]; continue
        def wt(i):
            c = row[i][2]
            if not use_conf or c is None or c < 0: return 1.0
            if thresh is not None: return 1.0 if c >= thresh else 0.5
            return (c / 100.0) ** power
        sc = lambda s: (sum(wt(i) for i in g[s]), -min(g[s]))
        mem = g[max(g, key=sc)]
        if len(mem) >= 2:
            cc = Counter(exq(row[i][0], R[q]['db_id'])[1] for i in mem)
            t = max(cc.items(), key=lambda kv: kv[1])[0]
            mem = [i for i in mem if exq(row[i][0], R[q]['db_id'])[1] == t] or mem
            best = max(mem, key=lambda i: (float(SIGN @ form(row[i][0])), -i))
        else: best = min(mem)
        out[q] = row[best][1]
    return out
P0 = build(False); PS = build(True)
d0 = run8(P0, False)
print(f'  部署池(全本地,无置信度)                QM-TS {100*d0.mean():6.2f}')
ds = run8(PS, False)
print(f'  换入 4 个带置信度版本,普通计票            QM-TS {100*ds.mean():6.2f} '
      f'(Δ{100*(ds.mean()-d0.mean()):+5.2f})  ← 含来源与"要求自评"的代价')
for nm, kw in (('线性 w=conf/100', dict(power=1.0)), ('平方 w=(conf/100)²', dict(power=2.0)),
               ('四次方 w=(conf/100)⁴', dict(power=4.0)),
               ('阈值 conf≥95', dict(thresh=95)), ('阈值 conf=100', dict(thresh=100))):
    v = run8(PS, True, **kw)
    w = int(((v == 1) & (ds == 0)).sum()); l = int(((v == 0) & (ds == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    lo, hi, p = boot(v, ds)
    print(f'  ★{nm:26s} QM-TS {100*v.mean():6.2f} (Δ vs 同池普通计票 '
          f'{100*(v.mean()-ds.mean()):+5.2f}) 赢{w:3d}/输{l:3d} χ²={chi:5.2f}'
          f'{" SIG" if chi > 3.84 else ""}  [{lo:+.2f},{hi:+.2f}] P={100*p:.0f}%')
