#!/usr/bin/env python3
"""e081 step 39: EQUAL-SIZE REPLACEMENT instead of expansion.

Adding candidates was always negative (total count up -> consensus diluted). Replacement keeps the
pool size fixed, so the consensus base is untouched and only complementarity changes. Tests:
  (a) every single swap (8 slots x 13 replacements = 104)
  (b) the user's specific proposals: e020->e015, e054->e018, e056->e012
  (c) quality-aware channel allocation: move slots from the retrieval channel (error-correlation
      61.3% internal) to the no-think channel (49.1%/51.0%, and 43.8% of correct clusters vs a
      22.6% global share)
Any winner from the 104-way search is then re-checked with a dialogue-level split, because searching
104 options on dev is dev-fitting.
"""
import json, os, re, sys, itertools, random
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache21.jsonl', encoding='utf-8')]
N = len(R)
NAMES = [c['name'] for c in R[0]['cands']]
IDX = {n: i for i, n in enumerate(NAMES)}
BASE8 = list(range(8))
SHORT = {n: n.split('_')[0] for n in NAMES}
# channel of each candidate
CHAN = {0: 'R', 1: 'R', 2: 'R', 3: 'R', 4: 'N', 5: 'N', 6: 'I', 7: 'L',
        IDX['e063_bm25']: 'R', IDX['e060_derive']: 'R', IDX['e065_softshape']: 'R',
        IDX['e068_skel_join']: 'R', IDX['e062_skeleton_demo']: 'R',
        IDX['e018_plain_think_qwen']: 'T', IDX['e030_online_repair']: 'T', IDX['e064_gplan']: 'T',
        IDX['e013_iso_retrieval_qwen']: 'N', IDX['e015_embed_retrieval_qwen']: 'N',
        IDX['e016_ctxembed_qwen']: 'N', IDX['e010_slotvalue_qwen']: 'N',
        IDX['e012_rolestate_qwen']: 'N'}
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


def pick(r, pool):
    g = defaultdict(list)
    for i in pool:
        if r['cands'][i]['sig'] is not None: g[r['cands'][i]['sig']].append(i)
    if not g: return pool[0]
    mem = g[max(g, key=lambda s: (len(g[s]), -min(g[s])))]
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: cols(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


_EV = {}
def ev(pool):
    k = tuple(sorted(pool))
    if k not in _EV:
        _EV[k] = (np.array([r['cands'][pick(r, list(k))]['ts'] for r in R], int),
                  100*np.mean([any(r['cands'][i]['ts'] for i in k) for r in R]))
    return _EV[k]


base, base_or = ev(BASE8)
print(f'=== 基线 8 候选 QM-TS {100*base.mean():.2f}  oracle {base_or:.2f} ===\n')


def rep(nm, pool, quiet=False):
    v, orc = ev(pool)
    w = int(((v == 1) & (base == 0)).sum()); l = int(((base == 1) & (v == 0)).sum())
    chi = (w-l)**2/max(w+l, 1)
    if not quiet:
        print(f'  {nm:38s} QM-TS {100*v.mean():6.2f} (Δ{100*(v.mean()-base.mean()):+5.2f}) '
              f'oracle {orc:5.2f} 赢{w:3d}/输{l:3d} χ²={chi:5.2f}{" SIG" if chi > 3.84 else ""}')
    return v.mean(), orc, w, l


# ---------- (b) the user's specific proposals ----------
print('=== (b) 指定替换 ===')
for out_, in_ in [('e020_think_iso_retrieval', 'e015_embed_retrieval_qwen'),
                  ('e054_retrieval', 'e018_plain_think_qwen'),
                  ('e056_retr_k8', 'e012_rolestate_qwen')]:
    rep(f'{SHORT[out_]} → {SHORT[in_]}',
        [i for i in BASE8 if i != IDX[out_]] + [IDX[in_]])
p = [i for i in BASE8 if i not in (IDX['e020_think_iso_retrieval'], IDX['e056_retr_k8'])] + \
    [IDX['e015_embed_retrieval_qwen'], IDX['e012_rolestate_qwen']]
rep('e020→e015 且 e056→e012', p)
p2 = [i for i in BASE8 if i not in (IDX['e020_think_iso_retrieval'], IDX['e054_retrieval'],
                                    IDX['e056_retr_k8'])] + \
     [IDX['e015_embed_retrieval_qwen'], IDX['e018_plain_think_qwen'], IDX['e012_rolestate_qwen']]
rep('三处同时替换', p2)

# ---------- (a) exhaustive single swaps ----------
print('\n=== (a) 全部 104 种单次替换 —— 分布 ===')
out = []
for o in BASE8:
    for n_ in range(8, 21):
        m, orc, w, l = rep('', [i for i in BASE8 if i != o] + [n_], quiet=True)
        out.append((100*m, SHORT[NAMES[o]], SHORT[NAMES[n_]], orc, w, l))
arr = np.array([x[0] for x in out])
print(f'  最小 {arr.min():.2f}  中位 {np.median(arr):.2f}  最大 {arr.max():.2f}  '
      f'基线 {100*base.mean():.2f}')
print(f'  优于基线的替换数: {(arr > 100*base.mean()+1e-9).sum()}/104  '
      f'持平 {(np.abs(arr-100*base.mean())<1e-9).sum()}  更差 {(arr < 100*base.mean()-1e-9).sum()}')
print('  top8:')
for m, o, n_, orc, w, l in sorted(out, reverse=True)[:8]:
    print(f'    {o:6s} → {n_:6s}  QM-TS {m:6.2f} (Δ{m-100*base.mean():+5.2f}) '
          f'oracle {orc:5.2f} 赢{w:3d}/输{l:3d}')

# ---------- (c) quality-aware channel allocation ----------
print('\n=== (c) 质量感知配额:检索槽 → no-think 槽 ===')
NT = [IDX[n] for n in ['e013_iso_retrieval_qwen', 'e015_embed_retrieval_qwen',
                       'e016_ctxembed_qwen', 'e010_slotvalue_qwen', 'e012_rolestate_qwen']]
cur = Counter(CHAN[i] for i in BASE8)
print(f'  当前配额 R={cur["R"]} N={cur["N"]} I={cur["I"]} L={cur["L"]}')
for drop, add, lab in [([2], NT[:1], 'R4→R3, N2→N3 (去e056)'),
                       ([1, 2], NT[:2], 'R4→R2, N2→N4 (去e054,e056)'),
                       ([1, 2, 3], NT[:3], 'R4→R1, N2→N5'),
                       ([6], NT[:1], '去e020, N2→N3'),
                       ([6, 2], NT[:2], '去e020+e056, N2→N4')]:
    rep(lab, [i for i in BASE8 if i not in drop] + list(add))

# ---------- validation of the best swap by dialogue split ----------
best = max(out)
print(f'\n=== 最优替换 {best[1]}→{best[2]} 的对话级二分验证(防止 104 选 1 的拟合)===')
dl = sorted({r['dialog_id'] for r in R})
rng = random.Random(0)
o_i = [i for i in BASE8 if SHORT[NAMES[i]] == best[1]][0]
n_i = [i for i in range(21) if SHORT[NAMES[i]] == best[2]][0]
pool = [i for i in BASE8 if i != o_i] + [n_i]
v, _ = ev(pool)
gid = {d: i for i, d in enumerate(dl)}
idx = np.array([gid[r['dialog_id']] for r in R])
for trial in range(5):
    perm = list(range(len(dl))); rng.shuffle(perm)
    half = set(perm[:len(dl)//2])
    m = np.array([g in half for g in idx])
    print(f'  第{trial+1}次随机对半: A半 Δ{100*(v[m].mean()-base[m].mean()):+5.2f}  '
          f'B半 Δ{100*(v[~m].mean()-base[~m].mean()):+5.2f}')
