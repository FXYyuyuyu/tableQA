#!/usr/bin/env python3
"""e081 step 24b: MULTI-INSTANCE execution signature.

The signature so far comes from one database. The A-class (28 turns, 2.33pp) is precisely where
candidates coincide on the dev DB but differ semantically - only more data instances can separate
them. Run every candidate on the dev DB plus three self-generated perturbations (row-duplicated,
and two complementary halves) and use the joint result as the signature.

  (a) multi-instance signature as the level-1 clustering key
  (b) coarse dev-DB cluster + within-cluster refinement by multi-instance agreement, then column
      names, then the form rule
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); POOL = list(range(8))
PB = os.environ.get('POUT', '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/'
                            'a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/perturb')
INST = [('dev', 'data/sparc/database'), ('dup', f'{PB}/dup'), ('sub', f'{PB}/sub'),
        ('subb', f'{PB}/subb')]
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


_C = {}
def res(sql, db, dbdir):
    k = (dbdir, db, sql)
    if k not in _C:
        e = executor.run(sql or '', db, db_dir=dbdir)
        _C[k] = None if e.status != 'ok' else (tuple(sorted(e.rows)), len(e.columns),
                                               frozenset(c.lower() for c in e.columns))
    return _C[k]


def msig(sql, db):
    """joint signature across all instances; None if it fails or is empty on the dev DB"""
    out = []
    for nm, d in INST:
        r_ = res(sql, db, d)
        if nm == 'dev' and (r_ is None or len(r_[0]) == 0): return None, None
        out.append(None if r_ is None else (r_[0], r_[1]))
    dev = res(sql, db, INST[0][1])
    return tuple(out), dev[2]


print('执行中(8 候选 × 1203 轮 × 4 实例)...', flush=True)
M = {}
for n_, r in enumerate(R):
    db = r['db_id']
    M[(r['dialog_id'], r['turn_id'])] = [msig(c['sql'], db) for c in r['cands']]
    if (n_ + 1) % 300 == 0: print(f'  {n_+1}/{N}', flush=True)


def base_cluster(r):
    g = defaultdict(list)
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g


def pick_base(r):
    g = base_cluster(r)
    return min(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]) if g else 0


base_v = np.array([r['cands'][pick_base(r)]['ts'] for r in R], int)
print(f'\n=== 基线(dev 单实例签名 + 优先序)QM-TS {100*base_v.mean():.2f} ===')

# ---- how much does the extra instance actually split the current clusters? ----
split = tot = 0
for r in R:
    ms = M[(r['dialog_id'], r['turn_id'])]
    for s_, mem in base_cluster(r).items():
        if len(mem) < 2: continue
        tot += 1
        if len({ms[i][0] for i in mem}) > 1: split += 1
print(f'  多实例把当前簇进一步切开的比例: {split}/{tot} = {100*split/max(tot,1):.1f}%')


def run(name, fn):
    v = np.array([r['cands'][fn(r)]['ts'] for r in R], int)
    w = int(((v == 1) & (base_v == 0)).sum()); l = int(((base_v == 1) & (v == 0)).sum())
    chi = (w - l) ** 2 / max(w + l, 1)
    print(f'  {name:36s} QM-TS {100*v.mean():7.2f}  (Δ {100*(v.mean()-base_v.mean()):+6.2f})  '
          f'赢{w:3d}/输{l:3d}  χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
    return v


# (a) multi-instance signature as the level-1 key
def a_rule(r):
    ms = M[(r['dialog_id'], r['turn_id'])]
    g = defaultdict(list)
    for i in POOL:
        if ms[i][0] is not None: g[ms[i][0]].append(i)
    return min(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]) if g else 0


# (b) coarse cluster -> multi-instance majority -> column names -> form
def b_rule(r):
    g = base_cluster(r)
    if not g: return 0
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return min(mem)
    ms = M[(r['dialog_id'], r['turn_id'])]
    c = Counter(ms[i][0] for i in mem if ms[i][0] is not None)
    if c:
        top = max(c.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if ms[i][0] == top] or mem
    if len(mem) > 1:
        cc = Counter(ms[i][1] for i in mem if ms[i][1] is not None)
        if cc:
            tp = max(cc.items(), key=lambda kv: kv[1])[0]
            mem = [i for i in mem if ms[i][1] == tp] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


# reference: the current best (column names majority + form), no perturbation
def cur_best(r):
    g = base_cluster(r)
    if not g: return 0
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return min(mem)
    ms = M[(r['dialog_id'], r['turn_id'])]
    cc = Counter(ms[i][1] for i in mem if ms[i][1] is not None)
    if cc:
        tp = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if ms[i][1] == tp] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


print()
run('(a) 多实例签名作 level-1 聚类', a_rule)
run('(ref) 列名多数票 + 形式(当前最优)', cur_best)
run('(b) 簇内 多实例多数票 → 列名 → 形式', b_rule)

# ---------------- ordering / usage variants ----------------
def _colmaj(r, mem, ms):
    cc = Counter(ms[i][1] for i in mem if ms[i][1] is not None)
    if not cc: return mem
    tp = max(cc.items(), key=lambda kv: kv[1])[0]
    return [i for i in mem if ms[i][1] == tp] or mem


def _mimaj(r, mem, ms):
    c = Counter(ms[i][0] for i in mem if ms[i][0] is not None)
    if not c: return mem
    top = max(c.items(), key=lambda kv: kv[1])[0]
    return [i for i in mem if ms[i][0] == top] or mem


def _mimin(r, mem, ms):
    """prefer the MINORITY multi-instance behaviour (tests whether the majority shares an error)"""
    c = Counter(ms[i][0] for i in mem if ms[i][0] is not None)
    if len(c) < 2: return mem
    low = min(c.items(), key=lambda kv: (kv[1], str(kv[0])[:20]))[0]
    return [i for i in mem if ms[i][0] == low] or mem


def _dupstable(r, mem, ms):
    """prefer candidates whose result is UNCHANGED under row duplication (set-like semantics)"""
    keep = [i for i in mem if ms[i][0] and ms[i][0][0] is not None and ms[i][0][1] is not None
            and ms[i][0][0] == ms[i][0][1]]
    return keep or mem


def chain(*steps):
    def rule(r):
        g = base_cluster(r)
        if not g: return 0
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        if len(mem) < 2: return min(mem)
        ms = M[(r['dialog_id'], r['turn_id'])]
        for st in steps:
            if len(mem) < 2: break
            mem = st(r, mem, ms)
        return max(mem, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))
    return rule


print('\n=== 顺序与用法变体(全部以形式规则收尾)===')
run('列名多数票 → 形式(当前最优)', chain(_colmaj))
run('列名多数票 → 多实例多数票 → 形式', chain(_colmaj, _mimaj))
run('多实例多数票 → 列名多数票 → 形式', chain(_mimaj, _colmaj))
run('列名多数票 → 多实例少数派 → 形式', chain(_colmaj, _mimin))
run('列名多数票 → dup下结果不变 → 形式', chain(_colmaj, _dupstable))
run('dup下结果不变 → 列名多数票 → 形式', chain(_dupstable, _colmaj))
