#!/usr/bin/env python3
"""「让改进成为众数」的决定性检验(gold 探针 README 24.5 的方向修正)。

gold 探针测出:加**一个**完美候选的上限是 +1.75pp,因为它只是**一张票**;而共识规则要求正确
答案成为**众数**。所以正确的动作不是新增一个差异化候选,而是把已验证有效的机制铺到池中**多个**
成员上,让整池在同一批轮上一起答对。

e088 用的 transition_k=6 + 全 flag 关闭 **正是 e055 的配置**,即 e088 = e055 + 软先验 plan。
本次把同一协议铺到检索簇其余成员:e054(k=4)/ e056(k=8)/ e057(bge 向量检索)。
于是可以比较三种池:
    P0  原 8 候选                              (基线 71.07)
    P1  检索簇 4 个成员全部换成 plan 版         ← 「让改进成为众数」
    P2  原 8 + 4 个 plan 版 = 12 候选           ← 「新增孤票」的放大版(对照)
关键对照量:**正确候选数**在 gold 探针指认的那 261 轮上是否上升(那里原本平均只有 0.55/8)。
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


ADD = {'P055': 'e088_plansoft3', 'P054': 'e090_plansoft_e054',
       'P056': 'e090_plansoft_e056', 'P057': 'e090_plansoft_e057'}
LOADED = {}
for tag, run in ADD.items():
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    LOADED[tag] = d


def work(args):
    k, db, gold = args
    out = []
    for tag in ADD:
        raw = (LOADED[tag].get(k) or {}).get('pred_sql', '') or ''
        try: sql = repair(raw, db) if raw else ''
        except Exception: sql = raw
        ex = executor.run(sql or '', db)
        out.append({'name': tag, 'sql': sql, 'status': ex.status, 'n_rows': ex.n_rows,
                    'n_cols': len(ex.columns) if ex.status == 'ok' else 0,
                    'ts': bool(ex_correct(sql, gold, db)) if sql else False})
    # gold for the 261-turn reference set
    g = executor.run(gold, db)
    out.append({'name': 'GOLD', 'sql': gold, 'status': g.status, 'n_rows': g.n_rows,
                'n_cols': len(g.columns) if g.status == 'ok' else 0, 'ts': True})
    return out


R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
with ProcessPoolExecutor(max_workers=20) as ex:
    outs = list(ex.map(work, [((r['dialog_id'], r['turn_id']), r['db_id'], r['gold']) for r in R],
                       chunksize=8))
for r, o in zip(R, outs):
    r['cands'] = r['cands'] + o
    sigs = {}
    for c in r['cands']:
        c['sig'] = None
        if c['status'] == 'ok' and c['n_rows'] > 0:
            e = executor.run(c['sql'] or '', r['db_id'])
            c['sig'] = sigs.setdefault((tuple(sorted(e.rows)), len(e.columns)), len(sigs))
IDX = {c['name']: i for i, c in enumerate(R[0]['cands'])}
SH = ['e055_retr_k6', 'e054_retrieval', 'e056_retr_k8', 'e057_retr_embed',
      'e005_full_qwen', 'e007_mult_qwen', 'e020_think_iso_retrieval', 'NL_only']
B8 = [IDX[n] for n in SH]
PLAN = {'e055_retr_k6': IDX['P055'], 'e054_retrieval': IDX['P054'],
        'e056_retr_k8': IDX['P056'], 'e057_retr_embed': IDX['P057']}
SIGN = np.array([-1, 1, 1, -1, -1, 1], float); _C = {}


def colnames(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db)
        _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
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


def ev(pool):
    v = np.array([r['cands'][pick(r, pool)]['ts'] for r in R], int)
    o = 100 * np.mean([any(r['cands'][i]['ts'] for i in pool) for r in R])
    return v, o


base, base_or = ev(B8)
print('=== 单候选 TS:原版 vs plan 版 ===')
for n in SH[:4]:
    a = 100 * np.mean([r['cands'][IDX[n]]['ts'] for r in R])
    b = 100 * np.mean([r['cands'][PLAN[n]]['ts'] for r in R])
    print(f'  {n:24s} 原 {a:6.2f}  →  plan 版 {b:6.2f}  ({b-a:+5.2f})')

# 261 轮参照集:gold 入池后仍被簇间投票淘汰的轮
P9 = B8 + [IDX['GOLD']]
p9 = [pick(r, P9) for r in R]
ref = [i for i, (r, j) in enumerate(zip(R, p9))
       if not r['cands'][j]['ts'] and r['cands'][IDX['GOLD']]['sig'] is not None
       and r['cands'][j]['sig'] != r['cands'][IDX['GOLD']]['sig']]
print(f'\n=== gold 探针指认的 {len(ref)} 轮(簇间失手)上,正确候选数 ===')
nc0 = np.mean([sum(r['cands'][i]['ts'] for i in B8) for r in [R[i] for i in ref]])
P1 = [PLAN.get(n, IDX[n]) for n in SH]
nc1 = np.mean([sum(r['cands'][i]['ts'] for i in P1) for r in [R[i] for i in ref]])
print(f'  P0 原 8 候选      {nc0:.2f}/8')
print(f'  P1 检索簇换 plan  {nc1:.2f}/8   ({nc1-nc0:+.2f})')
print(f'  全体 1203 轮:P0 {np.mean([sum(r["cands"][i]["ts"] for i in B8) for r in R]):.2f}/8  '
      f'P1 {np.mean([sum(r["cands"][i]["ts"] for i in P1) for r in R]):.2f}/8')

print('\n=== 三种池 ===')
for nm, pool in (('P0 原 8 候选', B8),
                 ('P1 检索簇 4 个全换 plan 版', P1),
                 ('P2 原 8 + 4 个 plan 版(12)', B8 + [PLAN[n] for n in SH[:4]])):
    v, o = ev(pool)
    w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    d = '' if pool is B8 else f' (Δ{100*(v.mean()-base.mean()):+5.2f}) 赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}'
    print(f'  {nm:28s} QM-TS {100*v.mean():6.2f}  oracle {o:5.2f}{d}')

print('\n=== 逐个替换(单变量:一次只换一个检索成员)===')
for n in SH[:4]:
    pool = [PLAN[n] if x == n else IDX[x] for x in SH]
    v, o = ev(pool)
    w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
    print(f'  {n:24s}→plan  QM-TS {100*v.mean():6.2f} (Δ{100*(v.mean()-base.mean()):+5.2f}) '
          f'oracle {o:5.2f} 赢{w:3d}/输{l:3d} χ²={(w-l)**2/max(w+l,1):5.2f}')
# 累积:换 1/2/3/4 个
print('\n=== 累积替换(按 e055,e054,e056,e057 顺序)===')
for k in range(0, 5):
    pool = [PLAN[n] if n in SH[:k] else IDX[n] for n in SH]
    v, o = ev(pool)
    print(f'  换前 {k} 个  QM-TS {100*v.mean():6.2f} (Δ{100*(v.mean()-base.mean()):+5.2f})  oracle {o:5.2f}')
