#!/usr/bin/env python3
"""e130 形态3:只改造池内一部分通道(收空层 + 按库 5 折嵌套 CV)。"""
import json, sys, itertools, random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
CURBASE = ['e115c_e055_local', 'e115g_e054_local', 'e115h_e056_local', 'e115i_e057_local', 'e121c_e005_local', 'e121d_e007_local', 'e121b_e020_local', 'e121e_nl_local']
CURALT = {0: 'e129e_e055_nothinkhist', 1: 'e129f_e054_nothinkhist', 2: 'e129g_e056_nothinkhist', 3: 'e129h_e057_nothinkhist', 6: 'e129i_e020_nothinkhist'}
E127BASE = ['e115b_first_pool_form', 'e118a_plan2', 'e117b_edit', 'e120_e057_fp_embed', 'e121c_e005_local', 'e121d_e007_local', 'e118b_rewrite', 'e118d_compedit']
E127ALT = {0: 'e129a_e055fp_nothinkhist', 3: 'e129b_e057fp_nothinkhist', 7: 'e129c_compedit_nothinkhist'}
SHORT = {'e115c_e055_local': 'e055', 'e115g_e054_local': 'e054', 'e115h_e056_local': 'e056', 'e115i_e057_local': 'e057',
         'e121b_e020_local': 'e020', 'e115b_first_pool_form': 'e055fp', 'e120_e057_fp_embed': 'e057fp', 'e118d_compedit': '编辑词表'}
KEYS = sorted(set(CURBASE + list(CURALT.values()) + E127BASE + list(E127ALT.values())))
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, (None, None)
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, (((rows, len(cols)) if rows else ((), cols)), cols)
jobs = sorted({(sql(k, t), R[t]['db_id']) for k in KEYS for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
SIG = lambda k, t: EXE[(sql(k, t), R[t]['db_id'])][0]
COL = lambda k, t: EXE[(sql(k, t), R[t]['db_id'])][1]
FRM = {}
def frm(k, t):
    if (k, t) not in FRM: FRM[(k, t)] = float(E.SIGN @ E.form(sql(k, t)))
    return FRM[(k, t)]
def pick(t, pool):
    g = defaultdict(list)
    for k in pool:
        if SIG(k, t) is not None: g[SIG(k, t)].append(k)
    if not g: return pool[0]
    s = max(g, key=lambda s: (len(g[s]), -min(pool.index(k) for k in g[s]))); mem = g[s]
    if len(mem) < 2: return mem[0]
    lv = [k for k in mem if COL(k, t) is not None]
    if len(lv) >= 2:
        top = Counter(COL(k, t) for k in lv).most_common(1)[0][0]; lv = [k for k in lv if COL(k, t) == top]
    else: lv = mem
    return max(lv, key=lambda k: (frm(k, t), -pool.index(k)))
qm = lambda pool, idx: 100 * sum(ts(pick(t, pool), t) for t in idx) / len(idx)
DLG = defaultdict(list)
for t, r in enumerate(R): DLG[str(r['dialog_id'])].append(t)
def im(pool, idx):
    s = set(idx); ds = [v for v in DLG.values() if all(t in s for t in v)]
    return 100 * sum(all(ts(pick(t, pool), t) for t in v) for v in ds) / max(len(ds), 1)
ALLT = list(range(N))
DBS = sorted({r['db_id'] for r in R}); random.Random(0).shuffle(DBS)
folds = [DBS[i::5] for i in range(5)]
for nm, base, alt, prespec in (('现役 8 条', CURBASE, CURALT, {'(a) 换 IM 上升的四条': (0, 1, 2, 3), '(b) 换 IM 上升且 QM 不降的三条': (0, 1, 2)}),
                               ('重组池 e127', E127BASE, E127ALT, {'(a) 只换编辑词表': (7,), '(b) 只换编辑词表': (7,)})):
    slots = sorted(alt)
    def build(sub):
        p = list(base)
        for i in sub: p[i] = alt[i]
        return p
    combos = [c for r in range(len(slots) + 1) for c in itertools.combinations(slots, r)]
    print(f'\n######## {nm}:{len(combos)} 个组合(替换 {len(slots)} 个槽的任意子集)')
    base_q, base_i = qm(base, ALLT), im(base, ALLT)
    print(f'  原样:QM-TS {base_q:.2f}  IM-TS {base_i:.2f}')
    rows = sorted(((qm(build(c), ALLT), im(build(c), ALLT), c) for c in combos), reverse=True)
    print('  全量最优前 5(仅供参考,不可作结论):')
    for q, i, c in rows[:5]:
        print(f'    QM {q:6.2f}(Δ{q-base_q:+5.2f})  IM {i:5.2f}(Δ{i-base_i:+5.2f})  换 {[SHORT.get(alt[x], alt[x]) for x in c] or "无"}')
    print('  预先指定的组合:')
    for lab, c in prespec.items():
        c = tuple(x for x in c if x in alt)
        q, i = qm(build(c), ALLT), im(build(c), ALLT)
        print(f'    {lab:<28} QM {q:6.2f}(Δ{q-base_q:+5.2f})  IM {i:5.2f}(Δ{i-base_i:+5.2f})')
    agg = [0., 0., 0]
    for f in range(5):
        ho = set(folds[f]); tr = [t for t in ALLT if R[t]['db_id'] not in ho]; te = [t for t in ALLT if R[t]['db_id'] in ho]
        best = max(combos, key=lambda c: qm(build(c), tr))
        a, b = qm(build(best), te), qm(base, te)
        agg[0] += a * len(te); agg[1] += b * len(te); agg[2] += len(te)
        print(f'  折{f}({len(te)} 轮):选中换 {[SHORT.get(alt[x], alt[x]) for x in best] or "无"}  留出 {a:.2f}(原样 {b:.2f},Δ{a-b:+.2f})')
    print(f'  **嵌套 CV:部分改造 {agg[0]/agg[2]:.2f}  原样 {agg[1]/agg[2]:.2f}  Δ {(agg[0]-agg[1])/agg[2]:+.2f}**')
