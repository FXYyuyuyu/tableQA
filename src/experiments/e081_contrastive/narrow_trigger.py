#!/usr/bin/env python3
"""e081 step 36: Q4 + Q5.

Q4 Narrow the LLM trigger to the turns where the RULE HAS NOTHING TO GO ON - top-two clusters of
   (near-)equal size, i.e. the pick is decided by the default ordering alone. Sweep gap = 0 and 1,
   on raw size and on channel-effective size.
Q5 Previous-turn continuity, but (a) only enabled when the PREVIOUS turn was itself confidently
   decided (largest-cluster share above a threshold), and (b) scored as multi-turn PROGRESSION -
   whether the candidate inherits the historical filter conditions in the way the question's
   operation type implies - rather than as raw edit distance to the previous SQL.
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from mtsql.planning.transition import classify_op

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
TH = {(x['dialog_id'], x['turn_id']): x for x in
      map(json.loads, open('src/experiments/e081_contrastive/llm_pairwise_think.jsonl', encoding='utf-8'))}
N = len(R); POOL = list(range(8))
CH = {0: 'R', 1: 'R', 2: 'R', 3: 'R', 4: 'N', 5: 'N', 6: 'I', 7: 'L'}
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_C = {}
by = defaultdict(dict)
for r in R: by[r['dialog_id']][r['turn_id']] = r


def cols(sql, db):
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


def conds(sql):
    s = ' ' + re.sub(r'\s+', ' ', (sql or '').strip().lower()) + ' '
    m = re.search(r'\bwhere\b(.*?)(?:\bgroup by\b|\border by\b|\blimit\b|$)', s)
    if not m: return frozenset()
    return frozenset(re.sub(r'\s+', '', c.strip()) for c in re.split(r'\b(?:and|or)\b', m.group(1))
                     if c.strip())


def clusters(r):
    g = defaultdict(list)
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g


def eff(mem, d=0.4):
    c = Counter(CH[i] for i in mem)
    return sum(1 + d*(v-1) for v in c.values())


def intra(r, mem):
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: cols(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


def stage1(r):
    g = clusters(r)
    return intra(r, g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]) if g else 0


base = np.array([r['cands'][stage1(r)]['ts'] for r in R], int)
print(f'=== 阶段一基线 QM-TS {100*base.mean():.2f} ===')


def rep(nm, v, fired):
    w = int(((v == 1) & (base == 0)).sum()); l = int(((base == 1) & (v == 0)).sum())
    chi = (w-l)**2/max(w+l, 1)
    print(f'  {nm:38s} 触发{fired:4d}({100*fired/N:4.1f}%) QM-TS {100*v.mean():6.2f} '
          f'(Δ{100*(v.mean()-base.mean()):+5.2f}) 赢{w:3d}/输{l:3d} χ²={chi:5.2f}'
          f'{" SIG" if chi > 3.84 else ""}')


# ---------------- Q4: narrow LLM trigger ----------------
print('\n=== Q4:把 LLM 触发收窄到"规则纯靠默认排序"的轮次 ===')
for use_eff in [False, True]:
    for gap in [0, 1]:
        v = np.zeros(N, int); fired = 0
        for i, r in enumerate(R):
            p = stage1(r); g = clusters(r)
            k = (r['dialog_id'], r['turn_id'])
            if g and k in TH:
                sz = sorted(((eff(m) if use_eff else len(m)) for m in g.values()), reverse=True)
                if len(sz) >= 2 and sz[0] - sz[1] <= gap + 1e-9:
                    x = TH[k]; mem = g.get(r['cands'][x['best']]['sig'])
                    if mem and x['best'] != x['cur']:
                        p = intra(r, mem); fired += 1
            v[i] = r['cands'][p]['ts']
        rep(f'{"有效" if use_eff else "原始"}规模差<={gap}', v, fired)

# ---------------- Q5: gated multi-turn progression ----------------
print('\n=== Q5:前轮连贯性 —— 上一轮高置信才启用 + 递进合理性 ===')


def prev_info(r):
    p = by[r['dialog_id']].get(r['turn_id'] - 1)
    if not p: return None
    g = clusters(p)
    if not g: return None
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    share = len(mem) / sum(len(m) for m in g.values())
    return {'sql': p['cands'][intra(p, mem)]['sql'], 'share': share,
            'conds': conds(p['cands'][intra(p, mem)]['sql'])}


def hist_conds(r, back=3):
    out = set()
    for t in range(max(0, r['turn_id']-back), r['turn_id']):
        p = by[r['dialog_id']].get(t)
        if not p: continue
        g = clusters(p)
        if not g: continue
        mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
        out |= conds(p['cands'][intra(p, mem)]['sql'])
    return out


def progression(r, i, hc, op):
    """does this candidate inherit the historical filters the way the operation implies?"""
    c = conds(r['cands'][i]['sql'])
    if not hc: return 0.5
    keep = len(hc & c) / len(hc)
    if op in ('REFINE', 'SORT', 'AGGREGATE'): return keep          # should inherit
    if op == 'SET': return 1 - abs(keep - 0.5) * 2                 # partial change expected
    return 1 - keep                                                # SCRATCH: should NOT inherit


for share_min in [0.0, 0.5, 0.625, 0.75]:
    for gap in [0, 1]:
        v = np.zeros(N, int); fired = 0
        for i, r in enumerate(R):
            p = stage1(r); g = clusters(r)
            if g and len(g) >= 2:
                order = sorted(g, key=lambda s: (-len(g[s]), min(g[s])))
                if len(g[order[0]]) - len(g[order[1]]) <= gap:
                    pi = prev_info(r)
                    if pi and pi['share'] >= share_min:
                        hc = hist_conds(r); op = classify_op(r['question'])
                        def sc(s_):
                            return np.mean([progression(r, j, hc, op) for j in g[s_]])
                        ch = max(order[:2], key=lambda s_: (sc(s_), len(g[s_]), -min(g[s_])))
                        if ch != order[0]: fired += 1
                        p = intra(r, g[ch])
            v[i] = r['cands'][p]['ts']
        rep(f'上轮最大簇占比>={share_min:.3f}, 规模差<={gap}', v, fired)
