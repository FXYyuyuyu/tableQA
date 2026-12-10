#!/usr/bin/env python3
"""e081 step 34: integrate the triggered second-stage LLM check into the full pipeline and measure
the global effect, with the trigger applied exactly as it would be at deploy time.

Stage 1  8 candidates -> R1/R2 -> exec-signature clusters -> largest cluster
         -> intra-cluster: column-name majority, then the form rule            (= current best 71.07)
Stage 2  FIRES only when the top-two cluster sizes differ by <= 2. On those turns a Qwen3-8B
         think-mode pairwise judge (both orders, only order-consistent verdicts count) ranks the
         cluster representatives by Copeland score; the winner's cluster replaces stage 1's choice,
         and the stage-1 intra-cluster rule then picks the representative inside it.
Reports: hard-subset effect, global effect, McNemar, cost, and several confidence gates on top.
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
TH = {(x['dialog_id'], x['turn_id']): x for x in
      map(json.loads, open('src/experiments/e081_contrastive/llm_pairwise_think.jsonl', encoding='utf-8'))}
NT = {(x['dialog_id'], x['turn_id']): x for x in
      map(json.loads, open('src/experiments/e081_contrastive/llm_pairwise_cross.jsonl', encoding='utf-8'))}
N = len(R); POOL = list(range(8))
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_C = {}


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


def clusters(r):
    g = defaultdict(list)
    for i in POOL:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    return g


def intra(r, mem):
    """stage-1 intra-cluster rule: column-name majority, then form"""
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: cols(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        c = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(c.items(), key=lambda kv: kv[1])[0]]
    else:
        lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


def stage1(r):
    g = clusters(r)
    if not g: return 0
    return intra(r, g[max(g, key=lambda s: (len(g[s]), -min(g[s])))])


def stage2(r, LOG, cmin=0.0, mmin=1):
    """triggered override; returns the stage-1 answer when it does not fire"""
    k = (r['dialog_id'], r['turn_id'])
    x = LOG.get(k)
    s1 = stage1(r)
    if not x: return s1, False
    tot = x['flips'] + x['decided']
    consist = x['decided'] / max(tot, 1)
    w = x['wins']
    wb = w.get(str(x['best']), 0); wc = w.get(str(x['cur']), 0)
    if consist < cmin or (wb - wc) < mmin: return s1, False
    g = clusters(r)
    sig_best = r['cands'][x['best']]['sig']
    mem = g.get(sig_best)
    if not mem: return s1, False
    return intra(r, mem), True


base = np.array([r['cands'][stage1(r)]['ts'] for r in R], int)
print(f'=== 阶段一(当前最优)全量 QM-TS {100*base.mean():.2f} ===\n')


def report(nm, LOG, cmin, mmin):
    v = np.zeros(N, int); fired = 0
    for i, r in enumerate(R):
        p, f = stage2(r, LOG, cmin, mmin)
        v[i] = r['cands'][p]['ts']; fired += f
    w = int(((v == 1) & (base == 0)).sum()); l = int(((base == 1) & (v == 0)).sum())
    chi = (w-l)**2/max(w+l, 1)
    hard = [i for i, r in enumerate(R) if (r['dialog_id'], r['turn_id']) in LOG]
    print(f'  {nm:34s} 触发{fired:4d}({100*fired/N:4.1f}%)  全量 {100*v.mean():6.2f} '
          f'(Δ{100*(v.mean()-base.mean()):+5.2f})  赢{w:3d}/输{l:3d} χ²={chi:5.2f}'
          f'{" SIG" if chi > 3.84 else ""}   难例子集 {100*v[hard].mean():5.2f} '
          f'(基线 {100*base[hard].mean():5.2f})')
    return v


print('=== think 版(难例 gap<=2,129 轮)===')
best = report('无门控(全部改判)', TH, 0.0, 1)
for cm in [0.3, 0.5, 0.7, 1.0]:
    report(f'一致性>={cm:.1f}', TH, cm, 1)
for mm in [2, 3]:
    report(f'margin>={mm}', TH, 0.0, mm)
report('一致性>=0.5 且 margin>=2', TH, 0.5, 2)
print('\n=== no-think 对照(同样 gap<=2 子集)===')
NT2 = {k: v for k, v in NT.items() if k in TH}
report('no-think 无门控', NT2, 0.0, 1)

print('\n=== 成对判别准确率(仅两序一致、且一对一错的配对)===')
for nm, LOG in [('think', TH), ('no-think(同子集)', NT2)]:
    tot = hit = 0
    for x in LOG.values():
        for p in x['pairs']:
            if p.get('winner') is None or p['x_ts'] == p['y_ts']: continue
            tot += 1
            hit += (p['winner'] == p['x'] and p['x_ts']) or (p['winner'] == p['y'] and p['y_ts'])
    fl = sum(x['flips'] for x in LOG.values()); dc = sum(x['decided'] for x in LOG.values())
    print(f'  {nm:20s} 判准 {100*hit/max(tot,1):5.1f}% (n={tot})  翻转率 {100*fl/max(fl+dc,1):4.1f}%  '
          f'可判决配对 {dc}/{fl+dc}')

# cost
calls = sum((len(x['pairs']))*2 for x in TH.values())
print(f'\n=== 成本 ===')
print(f'  触发 {len(TH)} 轮 = 全量 {100*len(TH)/N:.1f}%,共 {calls} 次 think 调用 '
      f'= {calls/len(TH):.1f} 次/轮')
np.save('/tmp/_e081_stage2.npy', best)
