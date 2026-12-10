#!/usr/bin/env python3
"""e126 ① 首轮池的单链增益在池级落在哪:X′(四检索槽首轮池)vs Y(全原版),同环境,收空层选择。
② 共享承接接口的风险:当前池在追问轮靠"承接关系分歧"救回多少轮。"""
import json, os, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
sys.path.insert(0, 'src/experiments/e124_turn_relation')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
import sqlglot
from sqlglot import exp
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
Y = ['e115c_e055_local', 'e115g_e054_local', 'e115h_e056_local', 'e115i_e057_local',
     'e121c_e005_local', 'e121d_e007_local', 'e121b_e020_local', 'e121e_nl_local']
XP = ['e115b_first_pool_form', 'e115d_e054_fp', 'e115e_e056_fp', 'e120_e057_fp_embed'] + Y[4:]
ALLK = sorted(set(Y + XP))
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, (None, None)
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, (((rows, len(cols)) if rows else ((), cols)), cols)
jobs = sorted({(sql(k, t), R[t]['db_id']) for k in ALLK for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
SIG = lambda k, t: EXE[(sql(k, t), R[t]['db_id'])][0]
COL = lambda k, t: EXE[(sql(k, t), R[t]['db_id'])][1]
FRM = lambda k, t: float(E.SIGN @ E.form(sql(k, t)))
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
    return max(lv, key=lambda k: (FRM(k, t), -pool.index(k)))
F0 = [t for t in range(N) if R[t]['turn_id'] == 0]; FF = [t for t in range(N) if R[t]['turn_id'] > 0]
PY = {t: ts(pick(t, Y), t) for t in range(N)}; PX = {t: ts(pick(t, XP), t) for t in range(N)}
print('=== ① 池级增益的去向(X′ 四检索槽首轮池 vs Y 全原版,收空层)===')
for nm, idx in (('首轮', F0), ('追问轮', FF), ('全部', range(N))):
    idx = list(idx); y = sum(PY[t] for t in idx); x = sum(PX[t] for t in idx)
    w = sum(1 for t in idx if PX[t] and not PY[t]); l = sum(1 for t in idx if PY[t] and not PX[t])
    print(f'  {nm:<6}{len(idx):>5} 轮  Y {100*y/len(idx):6.2f}  X′ {100*x/len(idx):6.2f}  Δ {100*(x-y)/len(idx):+5.2f}  (赢 {w} / 输 {l})')
print('\n  单链首轮翻对的轮,池(Y)本来就答对了吗?')
fp_pairs = list(zip(Y[:4], XP[:4]))
fix = Counter(); brk = Counter()
for a, b in fp_pairs:
    for t in F0:
        if ts(b, t) and not ts(a, t): fix['池已对' if PY[t] else '池原错'] += 1
        if ts(a, t) and not ts(b, t): brk['池已对' if PY[t] else '池原错'] += 1
print(f'    单链翻对 {sum(fix.values())} 次:其中池(Y)已答对 {fix["池已对"]}({100*fix["池已对"]/max(sum(fix.values()),1):.0f}%),池原本答错 {fix["池原错"]}')
print(f'    单链翻错 {sum(brk.values())} 次:其中池(Y)已答对 {brk["池已对"]},池原本答错 {brk["池原错"]}')
print('\n  首轮提示词多样性(描述):原版四检索槽首轮 SQL 两两逐字相同率')
same = [sum(1 for t in F0 if sql(a, t).strip() == sql(b, t).strip()) / len(F0) for a, b in itertools.combinations(Y[:4], 2)]
same_all = [sum(1 for t in F0 if sql(a, t).strip() == sql(b, t).strip()) / len(F0) for a, b in itertools.combinations(Y, 2)]
fol = [sum(1 for t in FF if SIG(a, t) is not None and SIG(a, t) == SIG(b, t)) / len(FF) for a, b in itertools.combinations(Y[:4], 2)]
f0s = [sum(1 for t in F0 if SIG(a, t) is not None and SIG(a, t) == SIG(b, t)) / len(F0) for a, b in itertools.combinations(Y[:4], 2)]
print(f'    四检索槽之间:首轮 SQL 逐字相同 {100*sum(same)/len(same):.1f}% / 首轮结果相同 {100*sum(f0s)/len(f0s):.1f}% / 追问轮结果相同 {100*sum(fol)/len(fol):.1f}%')
print(f'    八槽全体:首轮 SQL 逐字相同 {100*sum(same_all)/len(same_all):.1f}%')

# ② 承接关系
def parse(s):
    try: return sqlglot.parse_one(s, read='sqlite')
    except Exception: return None
def feats(a):
    if a is None: return None
    sel = tuple(sorted(e.sql().lower() for e in (a.args.get('expressions') or [])))
    tabs = tuple(sorted({x.name.lower() for x in a.find_all(exp.Table)}))
    w = a.args.get('where')
    conj = frozenset(x.sql().lower() for x in (w.this.flatten() if w and isinstance(w.this, exp.And) else ([w.this] if w else [])))
    grp = tuple(sorted(e.sql().lower() for e in (a.args.get('group').expressions if a.args.get('group') else [])))
    return dict(sel=sel, tabs=tabs, conj=conj, grp=grp, order=bool(a.args.get('order')), lim=bool(a.args.get('limit')),
                agg=any(list(e.find_all(exp.AggFunc)) for e in (a.args.get('expressions') or [])))
def rel(p, c):
    fp, fc = feats(parse(p)), feats(parse(c))
    if not fp or not fc: return 'unparsed'
    if fp['tabs'] != fc['tabs']: return 'switch'
    ss, sg = fp['sel'] == fc['sel'], fp['grp'] == fc['grp']
    sp, sc = fp['conj'], fc['conj']
    if ss and sg:
        if sc > sp: return 'refine'
        if sc < sp: return 'relax'
        if sc != sp: return 'replace'
        if (fp['order'], fp['lim']) != (fc['order'], fc['lim']): return 'sort'
        return 'same'
    if sp == sc and not ss: return 'proj'
    if fc['agg'] != fp['agg'] or not sg: return 'aggregate'
    return 'mixed'
PREV = {}
for t in range(N):
    if R[t]['turn_id'] > 0: PREV[t] = t - 1
    assert R[t]['turn_id'] == 0 or (R[t-1]['dialog_id'] == R[t]['dialog_id'] and R[t-1]['turn_id'] == R[t]['turn_id'] - 1)
print('\n=== ② 共享承接接口的风险(Y 池,dev 追问轮)===')
cat = Counter(); ok = Counter(); rescued = 0; n_rel_div = 0
for t in FF:
    p = PREV[t]; g = rel(R[p]['gold'], R[t]['gold'])
    rels = {k: rel(sql(k, p), sql(k, t)) for k in Y}
    cc = Counter(rels.values()); maj = cc.most_common(1)[0][0]
    if len(cc) > 1: n_rel_div += 1
    key = '多数关系=gold' if maj == g else '多数关系≠gold'
    cat[key] += 1; ok[key] += PY[t]
    win = pick(t, Y)
    if maj != g and PY[t] and rels[win] != maj: rescued += 1
print(f'  追问轮 {len(FF)} 轮;八槽承接关系存在分歧的轮 {n_rel_div}({100*n_rel_div/len(FF):.1f}%)')
for k in ('多数关系=gold', '多数关系≠gold'):
    print(f'  {k:<14} {cat[k]:>4} 轮({100*cat[k]/len(FF):4.1f}%)  池答对 {100*ok[k]/max(cat[k],1):5.1f}%')
print(f'  其中"多数关系错、但池选中了少数关系的候选且答对"= {rescued} 轮  ← 共享接口若采用多数解读,这些轮会丢')
nl_only = sum(1 for t in FF if PY[t] and pick(t, Y) == 'e121e_nl_local')
print(f'  池选中 NL 仅问句通道且答对的追问轮 {nl_only}(该通道不看前轮 SQL,是现役池里唯一"不同方式处理历史"的通道)')
