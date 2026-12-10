#!/usr/bin/env python3
"""e081 step 20: the user's two proposals for a better selector.

(1a) "Which candidate better EXPLAINS the current turn's semantic change relative to the dialogue?"
     Never tested. The follow-up question describes a DELTA from turn t-1; the candidate's SQL is
     also a delta from the previous SQL. Score how well the observed SQL-edit matches the edit the
     question implies (classify_op) - plus edit MINIMALITY (over-editing vs under-editing).
(1b) "Pick the candidate minimising execution-semantic distance to the others" = the medoid. The
     GLOBAL medoid was tested in step 18 (worse). Here the TWO-STAGE form the user describes:
     stage 1 = largest exact-signature cluster, stage 2 = medoid inside it.

Metric: within-turn pairwise AUC + end-to-end QM-TS with McNemar.
"""
import json, os, re, sys
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from mtsql.planning.transition import classify_op

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); POOL = list(range(8))
by = defaultdict(dict)
for r in R: by[r['dialog_id']][r['turn_id']] = r


def parse(sql):
    s = ' ' + re.sub(r'\s+', ' ', (sql or '').strip().lower()) + ' '
    m = re.search(r' select (.*?) from ', s)
    proj = re.sub(r'\s+', '', m.group(1)) if m else ''
    wm = re.search(r'\bwhere\b(.*?)(?:\bgroup by\b|\border by\b|\blimit\b|$)', s)
    conds = set()
    if wm:
        for c in re.split(r'\b(?:and|or)\b', wm.group(1)):
            c = re.sub(r'\s+', '', c.strip())
            if c: conds.add(c)
    om = re.search(r'\border by\b(.*?)(?:\blimit\b|$)', s)
    return dict(proj=proj, conds=conds,
                tabs=frozenset(re.findall(r'\b(?:from|join)\s+([a-z_][a-z0-9_]*)', s)),
                order=re.sub(r'\s+', '', om.group(1)) if om else '',
                lim=bool(re.search(r'\blimit\b', s)),
                agg=frozenset(re.findall(r'\b(count|sum|avg|min|max)\s*\(', s)),
                grp=bool(re.search(r'\bgroup by\b', s)),
                setop=bool(re.search(r'\b(union|intersect|except)\b', s)))


def delta(p, c):
    """observed edit from prev SQL to candidate SQL"""
    return dict(add_cond=len(c['conds'] - p['conds']), del_cond=len(p['conds'] - c['conds']),
                proj_ch=int(c['proj'] != p['proj']), tab_ch=int(c['tabs'] != p['tabs']),
                ord_add=int(bool(c['order']) and not p['order']),
                ord_ch=int(c['order'] != p['order']),
                lim_add=int(c['lim'] and not p['lim']),
                agg_add=len(c['agg'] - p['agg']), grp_add=int(c['grp'] and not p['grp']),
                set_add=int(c['setop'] and not p['setop']),
                size=(len(c['conds'] ^ p['conds']) + int(c['proj'] != p['proj'])
                      + int(c['tabs'] != p['tabs']) + int(c['order'] != p['order'])
                      + int(c['lim'] != p['lim']) + len(c['agg'] ^ p['agg'])
                      + int(c['grp'] != p['grp']) + int(c['setop'] != p['setop'])))


def expect(op, d):
    """does the observed edit match what the question's operation type implies?"""
    if op == 'AGGREGATE': return float(d['agg_add'] > 0 or d['grp_add'])
    if op == 'SORT':      return float(d['ord_add'] or d['ord_ch'] or d['lim_add'])
    if op == 'SET':       return float(d['set_add'] or d['add_cond'] > 0 or d['del_cond'] > 0)
    if op == 'REFINE':    return float(d['add_cond'] > 0 or d['proj_ch'])
    return 0.5                                              # SCRATCH: no expectation


_EX = {}
def ex(sql, db):
    k = (db, sql)
    if k not in _EX:
        e = executor.run(sql or '', db)
        _EX[k] = None if e.status != 'ok' else {'rows': frozenset(e.rows),
                                                'cols': frozenset(c.lower() for c in e.columns),
                                                'vals': frozenset(v.lower() for row in e.rows[:400]
                                                                  for v in row if v != ''),
                                                'n': len(e.rows)}
    return _EX[k]


def jac(a, b): return len(a & b) / max(len(a | b), 1) if (a or b) else 0.0


def naive(r):
    g = defaultdict(list)
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g, (min(g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]) if g else 0)


SIGS = {'编辑类型匹配问句算子': lambda f: f['match'],
        '编辑规模(负)':        lambda f: -f['size'],
        '编辑规模=0(负)':      lambda f: -float(f['size'] == 0),
        '编辑规模适中(1-3)':    lambda f: float(1 <= f['size'] <= 3),
        '新增条件数':          lambda f: float(f['add_cond']),
        '删除条件数(负)':       lambda f: -float(f['del_cond']),
        '表集合未变':          lambda f: -float(f['tab_ch']),
        '投影未变':           lambda f: -float(f['proj_ch']),
        '匹配×规模适中':        lambda f: f['match'] * float(1 <= f['size'] <= 3)}
acc = {k: [0.0, 0] for k in SIGS}; npair = 0
FEAT = {}
for r in R:
    if r['turn_id'] == 0: continue
    p = by[r['dialog_id']].get(r['turn_id'] - 1)
    if not p: continue
    _, pi = naive(p)
    P = parse(p['cands'][pi]['sql']); op = classify_op(r['question'])
    fs = {}
    for i in POOL:
        d = delta(P, parse(r['cands'][i]['sql']))
        d['match'] = expect(op, d)
        fs[i] = d
    FEAT[(r['dialog_id'], r['turn_id'])] = fs
    good = [i for i in POOL if r['cands'][i]['ts']]
    bad = [i for i in POOL if not r['cands'][i]['ts'] and r['cands'][i]['sql']]
    for a in good:
        for b in bad:
            npair += 1
            for nm, fn in SIGS.items():
                va, vb = fn(fs[a]), fn(fs[b])
                acc[nm][0] += 1.0 if va > vb else (0.5 if va == vb else 0.0)
                acc[nm][1] += 1
print(f'=== 1a 语义变化解释度:轮内配对 AUC(仅 follow-up 轮, {npair} 对)===')
for a, nm in sorted(((v[0]/max(v[1],1), nm) for nm, v in acc.items()), key=lambda x: -abs(x[0]-0.5)):
    st = ' ***' if abs(a-0.5) > 0.05 else (' *' if abs(a-0.5) > 0.02 else '')
    print(f'  {nm:22s} {a:7.3f}{st}')

# -------- end-to-end rules --------
def run(rep):
    ok = w = l = 0
    for r in R:
        g, nv = naive(r)
        b = rep(r, g, nv)
        a = r['cands'][nv]['ts']; bb = r['cands'][b]['ts']
        ok += bb; w += (bb and not a); l += (a and not bb)
    chi = (w - l) ** 2 / max(w + l, 1)
    return 100*ok/N, w, l, chi


base = run(lambda r, g, nv: nv)[0]
print(f'\n=== 端到端(朴素基线 {base:.2f})===')


def two_stage_delta(r, g, nv):
    """stage 1 largest cluster, stage 2 = best semantic-change explanation inside it"""
    if not g or r['turn_id'] == 0: return nv
    fs = FEAT.get((r['dialog_id'], r['turn_id']))
    if not fs: return nv
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    return max(mem, key=lambda i: (fs[i]['match'], -fs[i]['size'], -i))


def cross_delta(r, g, nv):
    """cluster score = size, tie/near-tie broken by best delta match across clusters"""
    if not g or r['turn_id'] == 0: return nv
    fs = FEAT.get((r['dialog_id'], r['turn_id']))
    if not fs: return nv
    best = max(g, key=lambda s: (len(g[s]), sum(fs[i]['match'] for i in g[s])/len(g[s]), -min(g[s])))
    return max(g[best], key=lambda i: (fs[i]['match'], -fs[i]['size'], -i))


def medoid_in_cluster(r, g, nv):
    """stage 1 largest cluster, stage 2 medoid by execution-semantic distance INSIDE it"""
    if not g: return nv
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return nv
    db = r['db_id']; E = {i: ex(r['cands'][i]['sql'], db) for i in mem}
    live = [i for i in mem if E[i]]
    if len(live) < 2: return nv
    def tot(i):
        return sum((jac(E[i]['rows'], E[j]['rows']) + jac(E[i]['vals'], E[j]['vals'])
                    + jac(E[i]['cols'], E[j]['cols'])) / 3 for j in live if j != i)
    return max(live, key=lambda i: (tot(i), -i))


for nm, fn in [('1a 两阶段:簇内按语义变化', two_stage_delta),
               ('1a 跨簇:簇内均值语义变化', cross_delta),
               ('1b 两阶段:簇内执行距离最小', medoid_in_cluster)]:
    v, w, l, chi = run(fn)
    print(f'  {nm:26s} QM-TS {v:.2f}  (Δ {v-base:+.2f})  赢{w:3d}/输{l:3d}  χ²={chi:.2f}'
          f'{" SIG" if chi > 3.84 else ""}')
