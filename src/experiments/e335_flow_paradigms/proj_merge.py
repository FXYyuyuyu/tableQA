#!/usr/bin/env python3
"""e335 用户 11-04 第 2 点分支 A(零 GPU):投影感知的投票(选择层，不改生成、不改评测)。
执行簇签名 = (行, 列数),SELECT * 与 SELECT Name 落在不同簇。这里把"一方的列子集(任意顺序)上行多重集 = 另一方全部行"的簇并成一个投票块：
块票数 = 各簇票数和;选票数最多的块(平局取最低槽),块内取票数最多的原簇(平局最低槽),再走原有簇内代表规则(stage2)。输出仍是一条具体 SQL,按官方 TS 判。
预登记：PM-all(全部轮)、PM-first(只首轮)。另报"投影放宽口径"(预测与 gold 只差投影也算对)仅作参考 —— 那是改了评测口径，不能与 Rose 比。
自检：不合并时须与基线逐轮一致。用法:proj_merge.py <sparc|cosql> <train|dev>"""
import os, sys, json
from collections import Counter, defaultdict
from itertools import permutations
from concurrent.futures import ProcessPoolExecutor
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
ds, sp = sys.argv[1], sys.argv[2]
if sp == 'train':
    sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
    from slot_swap import S, labeled
    from repr_rule import metr
    BR = {'sparc': ('e216_e055fp_firstA,e318t_plan1,e147_edit,e170_shapefirst_vhfollow,e147_e005,e318t_a7ng,e147_chainrw_v2,e147_compedit', 'e335ng_st'),
          'cosql': (','.join('e326t_' + c for c in 'e055fp_lesson plan1 edit e170fix e005 a7ng chainrw compedit'.split()), 'e335ng_ct')}[ds]
    A = [dict(t, cands=[dict(c, slot=k) for k, c in enumerate(t['cands'][:7])]) for t in labeled(ds, BR[0].split(','), BR[1])]
else:
    sys.path.insert(0, 'src/experiments/e331_divergence_repair')
    from diag import S, labels, prep, metr, NP
    DSN = {'sparc': 'SParC', 'cosql': 'CoSQL'}[ds]
    BR = {'sparc': 'e316r_e215d_e055fp_lessonfirst,e318d_plan1,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e313d_p5,e316r_e142_chainrw_bankv2',
          'cosql': 'e316c_e055fp_lesson,e318c_plan1,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw'}[ds].split(',')
    base = json.load(open(f'src/experiments/e273_select_train/cache_dev_{"e329cr" if ds == "cosql" else "e329sr"}.json'))

    def _p(a): return a, prep(*a)

    def chain(run):
        tr = {(str(t['dialog_id']), str(t['turn_id'])): t['pred_sql'] or '' for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
        raws = [(tr[(str(t['did']), str(t['tid']))], t['db']) for t in base]
        with ProcessPoolExecutor(NP) as ex: P = dict(ex.map(_p, sorted(set(raws)), chunksize=16))
        out = [dict(raw=r, sql=P[(r, db)][0], r4=P[(r, db)][1]) for r, db in raws]
        L = labels(f'{DSN} dev', {(c['sql'], t['gold'], t['db']) for c, t in zip(out, base)})
        for c, t in zip(out, base): c['ok'] = bool(c['sql']) and L.get((c['sql'], t['gold'], t['db']), False)
        return out
    A = [dict(t, cands=[dict(c, slot=k) for k, c in enumerate(cs)]) for t, cs in zip(base, zip(*[chain(r) for r in BR]))]
A = S.set_ctx(A)
FIRST = [int(t['tid']) == 0 for t in A]
_R = {}


def rows(sql, db):
    k = (db, sql)
    if k not in _R:
        try:
            e = S.executor.run(sql or '', db); _R[k] = (e.rows, len(e.columns)) if e.status == 'ok' else None
        except Exception: _R[k] = None
    return _R[k]


def cover(big, small):
    if big[1] < small[1] or big[1] > 6 or len(big[0]) != len(small[0]) or not small[0]: return False
    tgt = Counter(tuple(r) for r in small[0])
    return any(Counter(tuple(r[i] for i in p) for r in big[0]) == tgt for p in permutations(range(big[1]), small[1]))


def pequiv(a, b, db):
    x, y = rows(a, db), rows(b, db)
    return bool(x and y) and (cover(x, y) or cover(y, x))


def pm_select(t, merge=True):
    db = t['db']; cs = t['cands']; g = defaultdict(list)
    for j, c in enumerate(cs):
        e = S.exq(c['sql'], db)
        if e is not None: g[e['sig']].append(j)
    if not g or not merge: return S.select(t, prune=False, use_route=False)
    keys = list(g); par = list(range(len(keys)))
    def fd(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            if keys[a][0] != () and keys[b][0] != () and pequiv(cs[g[keys[a]][0]]['sql'], cs[g[keys[b]][0]]['sql'], db): par[fd(a)] = fd(b)
    blk = defaultdict(list)
    for i, k in enumerate(keys): blk[fd(i)].append(k)
    if all(len(v) == 1 for v in blk.values()): return S.select(t, prune=False, use_route=False)
    bw = max(blk.values(), key=lambda v: (sum(len(g[k]) for k in v), -min(cs[j]['slot'] for k in v for j in g[k])))
    kw = max(bw, key=lambda k: (len(g[k]), -min(cs[j]['slot'] for j in g[k])))
    return S.select(dict(t, cands=[cs[j] for j in g[kw]]), prune=False, use_route=False)


def proj_only(c_sql, g_sql, db): return pequiv(c_sql, g_sql, db)


W0 = [S.select(t, prune=False, use_route=False) for t in A]
q0, i0, _ = metr(A, [w['ok'] for w in W0])
Wn = [pm_select(t, merge=False) for t in A]
assert all(a['sql'] == b['sql'] for a, b in zip(W0, Wn)), '自检失败'
print(f'######## {ds} {sp} 部署 7 链 QM/IM {q0:.2f}/{i0:.2f}(不合并自检逐轮一致)', flush=True)
for nm, use in (('★PM-all', lambda f: True), ('★PM-first', lambda f: f)):
    W = [pm_select(t) if use(f) else w for t, f, w in zip(A, FIRST, W0)]
    q, im, _ = metr(A, [w['ok'] for w in W])
    for part, msk in (('首轮', True), ('追问', False)):
        I = [i for i, f in enumerate(FIRST) if f == msk]
        fw = sum(W[i]['ok'] and not W0[i]['ok'] for i in I); fl = sum(W0[i]['ok'] and not W[i]['ok'] for i in I)
        ch = sum(W[i]['sql'] != W0[i]['sql'] for i in I)
        print(f'  {nm:10s} {part}:改选 {ch} 轮，翻对/翻错 {fw}/{fl}', flush=True)
    print(f'  {nm:10s} QM/IM {q - q0:+.2f}/{im - i0:+.2f}', flush=True)
# 参考：投影放宽口径(不可与 Rose 比)
okr = [w['ok'] or (bool(w['sql']) and proj_only(w['sql'], t['gold'], t['db'])) for w, t in zip(W0, A)]
qr, ir, _ = metr(A, okr)
print(f'  [参考，改口径] 投影放宽 QM/IM {qr:.2f}/{ir:.2f}({qr - q0:+.2f}/{ir - i0:+.2f});首轮 {100 * sum(o for o, f in zip(okr, FIRST) if f) / sum(FIRST):.1f}'
      f' vs {100 * sum(w["ok"] for w, f in zip(W0, FIRST) if f) / sum(FIRST):.1f}', flush=True)
