#!/usr/bin/env python3
"""用户的问题:作用面在簇间,那为什么"用更优的单候选替换 8 候选里较差的那个"并不改善结果?

答案要在**票在哪里落地**这一层看,而不是在"候选谁更准"这一层看:
  共识规则不奖励准确率,只奖励"在共识当前答错的那批轮上答对"。
逐项测:
  1) 每个候选的整体 TS  vs  它在"共识已答对"的轮上的 TS  vs  在"共识答错"的轮上的 TS
  2) 候选强度与它的池内边际价值(留一)之间的相关
  3) 一次替换里,新候选答对的轮**落在哪一类**
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
SIGN = np.array([-1, 1, 1, -1, -1, 1], float); _C = {}
def colnames(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db); _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
    return _C[k]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def pick(r, pool):
    g = defaultdict(list)
    for i in pool:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    if not g: return pool[0]
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: colnames(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))

B8 = list(range(8))
base = np.array([r['cands'][pick(r, B8)]['ts'] for r in R], int)
WON, LOST = base == 1, base == 0
print(f'共识现状:答对 {WON.sum()} 轮 / 答错 {LOST.sum()} 轮\n')
print(f'{"候选":26s} {"整体TS":>7s} {"共识已对的854轮":>15s} {"共识答错的349轮":>15s} {"留一边际":>9s}')
rows = []
for i in B8:
    ts = np.array([r['cands'][i]['ts'] for r in R], int)
    loo = np.array([r['cands'][pick(r, [j for j in B8 if j != i])]['ts'] for r in R], int)
    marg = 100 * (base.mean() - loo.mean())
    rows.append((NAMES[i], 100*ts.mean(), 100*ts[WON].mean(), 100*ts[LOST].mean(), marg))
    print(f'  {NAMES[i]:24s} {100*ts.mean():7.2f} {100*ts[WON].mean():15.2f} '
          f'{100*ts[LOST].mean():15.2f} {marg:+9.2f}')
A = np.array([[r[1], r[2], r[3], r[4]] for r in rows])
print(f'\n  整体TS 与 留一边际 的相关 r={np.corrcoef(A[:,0], A[:,3])[0,1]:+.3f}')
print(f'  "共识答错轮上的TS" 与 留一边际 的相关 r={np.corrcoef(A[:,2], A[:,3])[0,1]:+.3f}')
print(f'  整体TS 与 "共识答错轮上TS" 的相关 r={np.corrcoef(A[:,0], A[:,2])[0,1]:+.3f}')

print('\n=== 一个候选答对的轮,落在哪一类 ===')
print(f'  {"候选":24s} {"答对轮":>6s} {"其中共识已对(冗余票)":>20s} {"共识答错(有用票)":>18s}')
for i in B8:
    ts = np.array([r['cands'][i]['ts'] for r in R], int).astype(bool)
    a = int((ts & WON).sum()); b = int((ts & LOST).sum())
    print(f'  {NAMES[i]:24s} {a+b:6d} {a:12d} ({100*a/(a+b):4.1f}%) {b:10d} ({100*b/(a+b):4.1f}%)')

print('\n=== 在共识答错的 349 轮上,正确候选数的分布 ===')
nc = np.array([sum(r['cands'][j]['ts'] for j in B8) for r in R])
print('  ' + '  '.join(f'{k}个对 {int((nc[LOST] == k).sum())}轮' for k in range(0, 6)))
print(f'  均值 {nc[LOST].mean():.2f}/8(全体 {nc.mean():.2f}/8)')
print(f'  ⇒ 替换只能改变这 349 轮里"有 1~3 个候选答对"的 {int(((nc[LOST]>=1)&(nc[LOST]<=3)).sum())} 轮,'
      f'\n    而要翻盘需要正确簇超过错误簇,单换一个候选最多 +1 票。')

# ---------------- 用这个视角重估我们造过的所有新候选 ----------------
print('\n=== 把"共识答错轮上的 TS"当作候选设计的目标函数,重估全部新候选 ===')
import sys as _s
_s.path.insert(0, 'src/experiments/e022_constraint_audit')
from concurrent.futures import ProcessPoolExecutor
from t2sql.genutil import ex_correct
_sv = _s.argv; _s.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
_s.argv = _sv
_SCH = load_schema('sparc'); _TSUP = train_join_support('sparc', _SCH); _FSUP = {}
def repair(sql, db):
    if db not in _FSUP: _FSUP[db] = full_support(db, _SCH[db], _TSUP)
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
    if s2: sql = s2
    return sql
NEW = {'e082 负例提示': 'e082_negative', 'e083 执行反馈': 'e083_execfeedback',
       'e084 答案形态优先': 'e084_denotation', 'e085 plan六槽': 'e085_planedit',
       'e086 plan+修TABLES': 'e086_planedit2', 'e087 plan+完整历史': 'e087_planfull',
       'e088 plan软先验3槽': 'e088_plansoft3', 'e089 plan软先验5槽': 'e089_plansoft5',
       'e090 plan/e054': 'e090_plansoft_e054', 'e090 plan/e056': 'e090_plansoft_e056',
       'e090 plan/e057': 'e090_plansoft_e057'}
NEW = {k: v for k, v in NEW.items() if os.path.exists(f'src/runs/{v}/traces.jsonl')}
L = {}
for k, v in NEW.items():
    d = {}
    for l in open(f'src/runs/{v}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    L[k] = d
def w(a):
    key, db, gold, tag = a
    raw = (L[tag].get(key) or {}).get('pred_sql', '') or ''
    try: sql = repair(raw, db) if raw else ''
    except Exception: sql = raw
    return bool(ex_correct(sql, gold, db)) if sql else False
jobs = [((r['dialog_id'], r['turn_id']), r['db_id'], r['gold'], t) for t in L for r in R]
with ProcessPoolExecutor(max_workers=20) as ex:
    res = list(ex.map(w, jobs, chunksize=16))
print(f'  {"候选":22s} {"整体TS":>7s} {"★共识答错349轮":>14s} {"有用票占比":>10s} {"池内Δ(扩容)":>12s}')
i = 0
for t in L:
    v = np.array(res[i:i+len(R)], int); i += len(R)
    a = int((v.astype(bool) & WON).sum()); b = int((v.astype(bool) & LOST).sum())
    print(f'  {t:22s} {100*v.mean():7.2f} {100*v[LOST].mean():14.2f} '
          f'{100*b/max(a+b,1):9.1f}%')
print(f'\n  参照:池内最强 e055 {5.75:.2f} / 最弱 e007 {16.09:.2f} —— 目标是把★这一列做高,'
      f'\n  而它与整体 TS 的相关是 r=−0.941。')
