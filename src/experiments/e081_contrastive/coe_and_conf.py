#!/usr/bin/env python3
"""两件事:
  A. 把本地 **CoE-SQL**(Chain-of-Edits,本仓的基线方法,`t2sql/`;Qwen3-8B 产物在
     `log/sparc/Qwen3-8B__..._coe/pred.sql`)作为候选评测 —— 用户指出我自造的三个编辑臂
     (e092)结果不好,而 CoE-SQL 是这条路线上**成熟的**实现。
     对齐已核验:gold 与 db_id 逐行 100% 匹配 cache 顺序。
  B. e093 自报置信度(CONFIDENCE 0-100 + AMBIGUITY):
     b1 轮内配对 AUC(同轮 对 vs 错,0.5=零信息)
     b2 校准曲线
     b3 置信度加权投票 / 作簇内打破平局 / 分层并入签名
     b4 AMBIGUITY 自述是否指向真实错误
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
COE = 'log/sparc/Qwen3-8B__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe'
coe_pred = [l.strip() for l in open(f'{COE}/pred.sql', encoding='utf-8') if l.strip()]
assert len(coe_pred) == len(R)
EXTRA = {'CoE-SQL': dict(zip(KEY, coe_pred))}
for tag, run in (('e092_edit_min', 'e092_edit_min'), ('e092_edit_script', 'e092_edit_script'),
                 ('e092_edit_rebase', 'e092_edit_rebase'), ('e093_conf', 'e093_confidence'),
                 ('e008b_binding', 'e008b_binding')):
    p = f'src/runs/{run}/traces.jsonl'
    if not os.path.exists(p): continue
    d = {}
    for l in open(p, encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t.get('pred_sql', '') or ''
    EXTRA[tag] = d
CONF = {}
for l in open('src/runs/e093_confidence/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l)
        CONF[(str(t['dialog_id']), t['turn_id'])] = (t.get('confidence', -1), t.get('ambiguity', ''))


def work(a):
    k, db, gold, tag = a
    raw = EXTRA[tag].get(k, '')
    try: sql = repair(raw, db) if raw else ''
    except Exception: sql = raw
    e = executor.run(sql or '', db)
    cols = tuple(c.lower() for c in e.columns) if e.status == 'ok' else None
    sg = None if e.status != 'ok' else ((tuple(sorted(e.rows)), len(e.columns)) if e.rows else ((), cols))
    return (sql, bool(ex_correct(sql, gold, db)) if sql else False, sg, cols)


tags = list(EXTRA)
with ProcessPoolExecutor(max_workers=20) as ex:
    res = list(ex.map(work, [(k, r['db_id'], r['gold'], t) for t in tags for k, r in zip(KEY, R)],
                      chunksize=32))
C = {}; i = 0
for t in tags:
    blk = res[i:i+len(R)]; i += len(R)
    C[t] = dict(sql=[b[0] for b in blk], ts=np.array([b[1] for b in blk], int),
                sig=[b[2] for b in blk], cols=[b[3] for b in blk])
# 现池
NAMES = [c['name'] for c in R[0]['cands']]
for j, nm in enumerate(NAMES):
    C[nm] = dict(sql=[r['cands'][j]['sql'] for r in R],
                 ts=np.array([r['cands'][j]['ts'] for r in R], int),
                 sig=[None] * len(R), cols=[None] * len(R))
    for q, r in enumerate(R):
        e = executor.run(r['cands'][j]['sql'] or '', r['db_id'])
        if e.status == 'ok':
            cl = tuple(c.lower() for c in e.columns)
            C[nm]['sig'][q] = (tuple(sorted(e.rows)), len(e.columns)) if e.rows else ((), cl)
            C[nm]['cols'][q] = cl
POOL = NAMES
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def realized(pool, wfun=None, tiefun=None):
    out = np.zeros(len(R), int)
    for q in range(len(R)):
        g = defaultdict(list)
        for pi, d in enumerate(pool):
            if C[d]['sig'][q] is not None: g[C[d]['sig'][q]].append(pi)
        if not g: out[q] = C[pool[0]]['ts'][q]; continue
        sc = (lambda s: (sum(wfun(pool[pi], q) for pi in g[s]), -min(g[s]))) if wfun else \
             (lambda s: (len(g[s]), -min(g[s])))
        mem = g[max(g, key=sc)]
        if len(mem) >= 2:
            cc = Counter(C[pool[pi]]['cols'][q] for pi in mem if C[pool[pi]]['cols'][q] is not None)
            if cc:
                top = max(cc.items(), key=lambda kv: kv[1])[0]
                m2 = [pi for pi in mem if C[pool[pi]]['cols'][q] == top]
                if m2: mem = m2
            key = tiefun if tiefun else (lambda pi: (float(SIGN @ form(C[pool[pi]]['sql'][q])), -pi))
            best = max(mem, key=lambda pi: key(pi) if tiefun is None else tiefun(pool[pi], q, pi))
        else: best = min(mem)
        out[q] = C[pool[best]]['ts'][q]
    return out
def orc(pool): return 100 * np.mean([any(C[d]['ts'][q] for d in pool) for q in range(len(R))])
bv = realized(POOL)
nobody = np.array([not any(C[d]['ts'][q] for d in POOL) for q in range(len(R))])
LOST = bv == 0
print(f'基线 QM-TS {100*bv.mean():.2f}  oracle {orc(POOL):.2f}  现池全错 {nobody.sum()} 轮\n')

print('=' * 74)
print('A. CoE-SQL(本仓基线方法)作为候选')
print('=' * 74)
print(f'  {"候选":20s} {"整体TS":>7s} {"共识答错轮TS":>12s} {"现池全错却它对":>12s} {"Δoracle":>8s} '
      f'{"对现池错误一致率":>14s}')
def agree(a, b):
    both = same = 0
    for q in range(len(R)):
        if C[a]['ts'][q] or C[b]['ts'][q] or not C[a]['sql'][q] or not C[b]['sql'][q]: continue
        both += 1; same += (C[a]['sig'][q] is not None and C[a]['sig'][q] == C[b]['sig'][q])
    return same / max(both, 1)
for t in ('CoE-SQL', 'e092_edit_min', 'e092_edit_script', 'e092_edit_rebase',
          'e008b_binding', 'e093_conf'):
    if t not in C: continue
    ag = np.mean([agree(t, p) for p in POOL])
    print(f'  {t:20s} {100*C[t]["ts"].mean():7.2f} {100*C[t]["ts"][LOST].mean():12.2f} '
          f'{int((C[t]["ts"] & nobody).sum()):12d} {orc(POOL+[t])-orc(POOL):+8.2f} {100*ag:14.1f}')
print(f'\n  {"池":40s} {"QM-TS":>7s} {"Δ":>6s} {"oracle":>7s} {"赢/输":>9s}')
for nm, pool in [('现池 8(基线)', POOL), ('现池 + CoE-SQL', POOL + ['CoE-SQL']),
                 ('现池 + CoE + binding', POOL + ['CoE-SQL', 'e008b_binding']),
                 ('现池 + CoE + edit_script', POOL + ['CoE-SQL', 'e092_edit_script']),
                 ('现池 + CoE + binding + edit_script',
                  POOL + ['CoE-SQL', 'e008b_binding', 'e092_edit_script'])] + \
                [(f'{o} → CoE-SQL(等规模替换)', [d for d in POOL if d != o] + ['CoE-SQL'])
                 for o in POOL]:
    pool = [d for d in pool if d in C]
    v = realized(pool)
    w = int(((v == 1) & (bv == 0)).sum()); l = int(((v == 0) & (bv == 1)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'  {nm:40s} {100*v.mean():7.2f} {100*(v.mean()-bv.mean()):+6.2f} {orc(pool):7.2f} '
          f'{w:4d}/{l:<4d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')

print('\n' + '=' * 74)
print('B. e093 模型自报置信度(DashScope 不回传 logprob,vLLM 需 GPU;这是唯一可得的置信度)')
print('=' * 74)
cf = np.array([CONF.get(k, (-1, ''))[0] for k in KEY], float)
ok = C['e093_conf']['ts']
print(f'  置信度分布:' + '  '.join(f'{v}分 {int((cf==v).sum())}轮' for v in
                                sorted(set(cf.tolist()))[:12]) +
      f'   均值 {cf.mean():.1f}  标准差 {cf.std():.1f}')

print('\n  b1 轮内配对 AUC —— 同一轮里,置信度能否区分对的候选与错的候选?')
print('     (e093 是单候选,故改问:置信度能否区分它自己答对的轮与答错的轮 = 全局 AUC;'
      '\n      并在**同一 db** 内配对以消除题目难度混淆)')
pos = cf[ok == 1]; neg = cf[ok == 0]
auc = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))
print(f'     全局 AUC {auc:.3f}(n对={len(pos)}×{len(neg)})')
bydb = defaultdict(lambda: ([], []))
for q, r in enumerate(R):
    bydb[r['db_id']][0 if ok[q] else 1].append(cf[q])
num = den = 0
for db, (p, n_) in bydb.items():
    for a in p:
        for b in n_:
            num += (a > b) + 0.5 * (a == b); den += 1
print(f'     同库配对 AUC {num/max(den,1):.3f}(n={den})')
bydep = defaultdict(lambda: ([], []))
for q, r in enumerate(R):
    bydep[min(r['turn_id'], 3)][0 if ok[q] else 1].append(cf[q])
num = den = 0
for d, (p, n_) in bydep.items():
    for a in p:
        for b in n_:
            num += (a > b) + 0.5 * (a == b); den += 1
print(f'     同轮深配对 AUC {num/max(den,1):.3f}(n={den})')

print('\n  b2 校准曲线:')
print(f'     {"置信度区间":12s} {"轮数":>5s} {"实际正确率":>8s}')
for lo, hi in ((0, 69), (70, 79), (80, 89), (90, 94), (95, 99), (100, 100)):
    m = (cf >= lo) & (cf <= hi)
    if m.sum():
        print(f'     [{lo:3d},{hi:3d}] {m.sum():9d} {100*ok[m].mean():8.1f}%')
print(f'     ⇒ 若校准良好,右列应随区间上升;实测斜率 = '
      f'{np.corrcoef(cf, ok)[0,1]:+.3f}(置信度与正确性的相关)')

print('\n  b3 置信度作为选择输入(把 e093 加入池,并用置信度加权/打破平局):')
P9 = POOL + ['e093_conf']
CW = {q: CONF.get(KEY[q], (50, ''))[0] / 100.0 for q in range(len(R))}
v0 = realized(P9)
def w_conf(d, q): return (CW[q] if d == 'e093_conf' else 1.0)
def w_conf2(d, q): return (2.0 * CW[q] if d == 'e093_conf' else 1.0)
for nm, kw in (('9 候选,等权(对照)', {}),
               ('9 候选,e093 按自报置信度加权', dict(wfun=w_conf)),
               ('9 候选,e093 置信度×2 加权', dict(wfun=w_conf2))):
    v = realized(P9, **kw)
    w = int(((v == 1) & (bv == 0)).sum()); l = int(((v == 0) & (bv == 1)).sum())
    print(f'     {nm:34s} QM-TS {100*v.mean():6.2f} (Δ{100*(v.mean()-bv.mean()):+5.2f}) '
          f'赢{w:3d}/输{l:3d}')
print('\n     置信度分层并入签名(高/中/低三档各自成簇):')
for cut in ((90,), (85, 95), (80, 90, 95)):
    out = []
    for q in range(len(R)):
        g = defaultdict(list)
        for pi, d in enumerate(P9):
            if C[d]['sig'][q] is None: continue
            lvl = sum(1 for c in cut if CW[q] * 100 >= c) if d == 'e093_conf' else -1
            g[(C[d]['sig'][q], lvl if d == 'e093_conf' else -1)].append(pi)
        if not g: out.append(C[P9[0]]['ts'][q]); continue
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        out.append(C[P9[min(mem)]]['ts'][q])
    out = np.array(out, int)
    print(f'     分档 {str(cut):16s} QM-TS {100*out.mean():6.2f} (Δ{100*(out.mean()-bv.mean()):+5.2f})')

print('\n  b4 AMBIGUITY 自述是否指向真实错误:')
amb = [CONF.get(k, (-1, ''))[1] for k in KEY]
has = np.array([bool(a) and a.strip().lower() not in ('none', 'none.', '"none"') for a in amb])
print(f'     自述有歧义的轮 {has.sum()}({100*has.mean():.1f}%);'
      f'其正确率 {100*ok[has].mean():.2f}  vs 自述无歧义 {100*ok[~has].mean():.2f}  '
      f'(差 {100*(ok[~has].mean()-ok[has].mean()):+.2f}pp)')
lift = (1 - ok[has].mean()) / max(1 - ok.mean(), 1e-9)
print(f'     作错误触发器:触发率 {100*has.mean():.1f}%,触发时错误率 {100*(1-ok[has].mean()):.1f}%,'
      f'lift {lift:.2f}')
