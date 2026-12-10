#!/usr/bin/env python3
"""e100 三问诊断:
  Q1 e097 单槽为何不稀释共识,e100 三槽为何稀释 —— 量化候选间解相关性的变化
  Q2 条件路由是否真的只影响触发轮?非触发轮被污染了吗?污染从哪来?
  Q3 DISTINCT 掉 13.1 的位置在哪;集合算子的"左右列数必须一致"能否用来提高路由准确性
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
sys.path.insert(0, 'src/experiments/e081_contrastive')
from t2sql import executor
from t2sql.genutil import ex_correct
from gen_struct2 import block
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
N = len(R); KEY = [(r['dialog_id'], r['turn_id']) for r in R]
QI = {KEY[q]: q for q in range(N)}
RUNS = {'e055': ('e100_cond', 'e091_api_e055'), 'e054': ('e100_cond_e054', 'e091_api_e054'),
        'e057': ('e100_cond_e057', 'e091_api_e057')}
def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t.get('pred_sql', '')
    return d
LC = {k: load(v[0]) for k, v in RUNS.items()}
LA = {k: load(v[1]) for k, v in RUNS.items()}
def w(a):
    s, g, db = a
    try: s2 = rep(s, db) if s else ''
    except Exception: s2 = s
    return s2, (bool(ex_correct(s2, g, db)) if s2 else False)
jobs = [(LL[k].get(KEY[q], '') or '', R[q]['gold'], R[q]['db_id'])
        for LL in (LC, LA) for k in RUNS for q in range(N)]
with ProcessPoolExecutor(max_workers=20) as ex:
    o = list(ex.map(w, jobs, chunksize=32))
D = {}; i = 0
for tag in ('c', 'a'):
    for k in RUNS: D[(tag, k)] = o[i:i+N]; i += N
TRIG = np.array([bool(block(R[q]['question'])[1]) for q in range(N)])
byd = defaultdict(list)
for q in range(N): byd[str(R[q]['dialog_id'])].append(q)
for d in byd: byd[d].sort(key=lambda q: R[q]['turn_id'])
DOWN = np.zeros(N, bool)
for v in byd.values():
    hit = False
    for q in v:
        if hit: DOWN[q] = True
        if TRIG[q]: hit = True
print('=== Q2 条件路由到底影响了哪些轮 ===')
print(f'  触发轮 {TRIG.sum()}(15.6%);触发轮的下游轮 {int(DOWN.sum())};'
      f'完全无关轮 {int((~TRIG & ~DOWN).sum())}')
def sig(s, db):
    e = executor.run(s or '', db)
    return None if e.status != 'ok' else ((tuple(sorted(e.rows)), len(e.columns)) if e.rows
                                          else ((), tuple(c.lower() for c in e.columns)))
print(f'\n  {"候选":8s} {"分区":14s} {"轮数":>5s} {"SQL 改变":>8s} {"API TS":>7s} {"e100 TS":>8s} {"Δ":>7s}')
for k in RUNS:
    ca = np.array([x[1] for x in D[('a', k)]], int); cc = np.array([x[1] for x in D[('c', k)]], int)
    for nm, m in (('触发轮', TRIG), ('下游轮', ~TRIG & DOWN), ('完全无关', ~TRIG & ~DOWN)):
        idx = np.where(m)[0]
        chg = sum(1 for q in idx if D[('a', k)][q][0] != D[('c', k)][q][0])
        print(f'  {k:8s} {nm:14s} {len(idx):5d} {chg:8d} {100*ca[idx].mean():7.2f} '
              f'{100*cc[idx].mean():8.2f} {100*(cc[idx].mean()-ca[idx].mean()):+7.2f}')
print('\n=== Q1 解相关性变化:三个槽位彼此的错误一致率 ===')
def agree(sa, ta, sb, tb):
    both = same = 0
    for q in range(N):
        if ta[q] or tb[q] or not sa[q] or not sb[q]: continue
        x, y = sig(sa[q], R[q]['db_id']), sig(sb[q], R[q]['db_id'])
        both += 1; same += (x is not None and x == y)
    return same / max(both, 1)
ks = list(RUNS)
for tag, nm in (('a', 'API 原版三槽'), ('c', 'e100 三槽')):
    vals = []
    for i2 in range(3):
        for j2 in range(i2+1, 3):
            a, b = ks[i2], ks[j2]
            sa = [x[0] for x in D[(tag, a)]]; ta = [x[1] for x in D[(tag, a)]]
            sb = [x[0] for x in D[(tag, b)]]; tb = [x[1] for x in D[(tag, b)]]
            vals.append(agree(sa, ta, sb, tb))
    print(f'  {nm:16s} 两两错误一致率 ' + ' / '.join(f'{100*v:.1f}%' for v in vals) +
          f'  均值 {100*np.mean(vals):.1f}%')
print(f'  对照:e097 只改 1 个槽(e055),另 7 槽完全不变 ⇒ 槽间一致率不受影响')
print('\n=== Q3a DISTINCT 掉在哪 ===')
def has_d(s): return ' distinct ' in ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
gd = np.array([has_d(R[q]['gold']) for q in range(N)])
for nm, m in (('触发轮', TRIG), ('下游轮', ~TRIG & DOWN), ('完全无关', ~TRIG & ~DOWN)):
    idx = [q for q in np.where(m)[0] if gd[q]]
    if not idx: continue
    a = np.mean([has_d(D[('a', 'e055')][q][0]) for q in idx])
    c = np.mean([has_d(D[('c', 'e055')][q][0]) for q in idx])
    print(f'  {nm:14s} gold 用 DISTINCT 的 {len(idx):3d} 轮:命中 API {100*a:5.1f}% '
          f'e100 {100*c:5.1f}%  Δ{100*(c-a):+5.1f}')
print('\n=== Q3b 集合算子的列数一致约束:能否作为路由/校验信号 ===')
def setop_parts(s):
    t = re.sub(r'\s+', ' ', (s or '').lower())
    for op in ('except', 'intersect', 'union'):
        if f' {op} ' in t:
            L, Rr = t.split(f' {op} ', 1)
            def ncol(x):
                m = re.search(r'select\s+(?:distinct\s+)?(.*?)\s+from\s', x + ' ')
                return len([y for y in m.group(1).split(',') if y.strip()]) if m else -1
            return op, ncol(L), ncol(Rr)
    return None, -1, -1
cnt = Counter(); bad = 0; badok = 0
for tag in ('a', 'c'):
    for k in RUNS:
        for q in range(N):
            s, t = D[(tag, k)][q]
            op, l_, r_ = setop_parts(s)
            if op is None: continue
            cnt[(tag, op)] += 1
            if l_ > 0 and r_ > 0 and l_ != r_:
                if tag == 'c': bad += 1; badok += t
print('  产出集合算子的次数:' + ', '.join(f'{a}-{b} {v}' for (a, b), v in sorted(cnt.items())))
print(f'  e100 中左右列数**不一致**的集合算子 {bad} 条,其中 TS 正确 {badok} '
      f'({100*badok/max(bad,1):.0f}%)')
tot = sum(v for (a, b), v in cnt.items() if a == 'c')
print(f'  ⇒ 列数不一致占 e100 全部集合算子的 {100*bad/max(tot,1):.1f}%,'
      f'{"可作确定性证伪" if bad and badok/max(bad,1) < 0.3 else "样本太少或精度不足"}')
