#!/usr/bin/env python3
"""e335 用户 11-04 第 2 点分支 B 的 J5(零 GPU):首轮 hard case 库 + 实例级触发。库只从 train 建(dev 自建 = 测试泄漏)。
hard case = train 首轮：池有正解、数票选错、胜者与 gold 不是只差投影(有链与 gold 一致 ⇒ gold 可信)。错误类型 = 胜者 vs gold 的 AST 差分。
触发 = 当前首轮问句与某 hard case 的 bge 余弦 ≥ τ(train 上排除同库，即按库留一)。
量：触发率、P(池首轮错 | 触发) 对基率、P(错且同类型 | 触发)。注入提示有用的必要条件：触发轮错率显著高于基率且同类型占多数。
用法:hard_j5.py <sparc|cosql>(同时报 train 留库与 dev)"""
import os, sys, json
import numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
ds = sys.argv[1]
sys.path[:0] = ['.', 'src', 'src/experiments/e326_cosql_train_mirror', 'src/experiments/e335_flow_paradigms']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import mtsql.planning.transition as TR
from slot_swap import S, labeled
import sqlglot
from sqlglot import exp
from itertools import permutations
ix = TR.TransitionIndex(ds)
BR = {'sparc': ('e216_e055fp_firstA,e318t_plan1,e147_edit,e170_shapefirst_vhfollow,e147_e005,e318t_a7ng,e147_chainrw_v2,e147_compedit', 'e335ng_st'),
      'cosql': (','.join('e326t_' + c for c in 'e055fp_lesson plan1 edit e170fix e005 a7ng chainrw compedit'.split()), 'e335ng_ct')}[ds]
TT = [dict(t, cands=[dict(c, slot=k) for k, c in enumerate(t['cands'][:7])]) for t in labeled(ds, BR[0].split(','), BR[1])]
TT = S.set_ctx(TT)


def rows(sql, db):
    try:
        e = S.executor.run(sql or '', db); return (e.rows, len(e.columns)) if e.status == 'ok' else None
    except Exception: return None


def pequiv(a, b, db):
    x, y = rows(a, db), rows(b, db)
    if not x or not y: return False
    def cover(big, small):
        if big[1] < small[1] or big[1] > 6 or len(big[0]) != len(small[0]) or not small[0]: return False
        tgt = Counter(tuple(r) for r in small[0])
        return any(Counter(tuple(r[i] for i in p) for r in big[0]) == tgt for p in permutations(range(big[1]), small[1]))
    return cover(x, y) or cover(y, x)


def nrm(e):
    e = e.copy()
    for c in e.find_all(exp.Column): c.set('table', None)
    return e.sql(dialect='sqlite').lower()


def feats(sql):
    try:
        a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
        sel = a if isinstance(a, exp.Select) else (a.find(exp.Select) or a); w = sel.args.get('where')
        conj = {nrm(c) for c in (w.this.flatten() if isinstance(w.this, exp.And) else [w.this])} if w else set()
        return dict(tabs=frozenset(t.name.lower() for t in a.find_all(exp.Table)), where=conj, agg=frozenset(type(x).__name__ for e in sel.expressions for x in e.find_all(exp.AggFunc)),
                    group=bool(sel.args.get('group')), order=bool(sel.args.get('order')), setnest=isinstance(a, (exp.Union, exp.Intersect, exp.Except)) or len(list(a.find_all(exp.Select))) > 1,
                    neg=bool(a.find(exp.Not)) or ' not in ' in (sql or '').lower() or 'except' in (sql or '').lower())
    except Exception: return None


def etype(win, gold):
    w, g = feats(win), feats(gold)
    if w is None or g is None: return 'NA'
    if w['neg'] != g['neg'] or w['setnest'] != g['setnest']: return 'NEG/嵌套'
    if w['tabs'] != g['tabs']: return '表'
    if w['agg'] != g['agg'] or w['group'] != g['group']: return '聚合/分组'
    if w['order'] != g['order']: return '排序'
    if w['where'] != g['where']:
        return '漏条件' if w['where'] < g['where'] else ('多条件' if w['where'] > g['where'] else '改条件')
    return '其他'


W = [S.select(t, prune=False, use_route=False) for t in TT]
F = [i for i, t in enumerate(TT) if int(t['tid']) == 0]
HARD = []
for i in F:
    t = TT[i]
    if not W[i]['ok'] and any(c['ok'] for c in t['cands']) and not pequiv(W[i]['sql'], t['gold'], t['db']):
        HARD.append(dict(i=i, q=t['q'], db=t['db'], et=etype(W[i]['sql'], t['gold'])))
print(f'######## {ds}:train 首轮 {len(F)},数票错 {sum(not W[i]["ok"] for i in F)}(基率 {100 * sum(not W[i]["ok"] for i in F) / len(F):.1f}%),'
      f'hard case {len(HARD)}:{dict(Counter(h["et"] for h in HARD).most_common())}', flush=True)
# 向量：train 首轮问句(与 first_turns 同序)/ dev 缓存
V = ix._first_emb(); ft = ix.first_turns(); fdb = ix._db_lists()[1]
pos = {(fdb[k], ft[k]['cur_q']): k for k in range(len(ft))}
def tvec(t): k = pos.get((t['db'], t['q'])); return None if k is None else V[k]
HV = np.stack([tvec(TT[h['i']]) for h in HARD]); HDB = [h['db'] for h in HARD]; HI = [h['i'] for h in HARD]


def fire_stats(items, nm):
    """items: [(vec, db, wrong, etype_if_wrong, self_i)]"""
    for tau in (0.70, 0.75, 0.80, 0.85, 0.90):
        nf = nw = ns = 0
        for v, db, wrong, et, si in items:
            if v is None: continue
            s = HV @ v
            ok = [k for k in range(len(HARD)) if HDB[k] != db and HI[k] != si]
            if not ok: continue
            k = max(ok, key=lambda k: s[k])
            if s[k] >= tau:
                nf += 1; nw += wrong; ns += wrong and et == HARD[k]['et']
        n = len(items)
        print(f'  {nm} τ={tau:.2f}:触发 {nf}/{n}({100 * nf / n:.1f}%)| 触发中池错 {nw}({100 * nw / max(1, nf):.1f}%)| 错且同类型 {ns}({100 * ns / max(1, nf):.1f}%)', flush=True)


items = []
for i in F:
    t = TT[i]; wrong = not W[i]['ok']
    items.append((tvec(t), t['db'], wrong, etype(W[i]['sql'], t['gold']) if wrong else None, i))
fire_stats(items, 'train 留库')
# dev
sys.path.insert(0, 'src/experiments/e331_divergence_repair')
from diag import labels, prep, NP
DSN = {'sparc': 'SParC', 'cosql': 'CoSQL'}[ds]
DBR = {'sparc': 'e316r_e215d_e055fp_lessonfirst,e318d_plan1,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e313d_p5,e316r_e142_chainrw_bankv2',
       'cosql': 'e316c_e055fp_lesson,e318c_plan1,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw'}[ds].split(',')
base = json.load(open(f'src/experiments/e273_select_train/cache_dev_{"e329cr" if ds == "cosql" else "e329sr"}.json'))
FD = [k for k, t in enumerate(base) if int(t['tid']) == 0]


def chain(run):
    tr = {(str(t['dialog_id']), str(t['turn_id'])): t['pred_sql'] or '' for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
    raws = [(tr[(str(base[k]['did']), str(base[k]['tid']))], base[k]['db']) for k in FD]
    out = [dict(raw=r, sql=prep(r, db)[0]) for r, db in raws]
    L = labels(f'{DSN} dev', {(c['sql'], base[k]['gold'], base[k]['db']) for c, k in zip(out, FD)})
    for c, k in zip(out, FD): c['ok'] = bool(c['sql']) and L.get((c['sql'], base[k]['gold'], base[k]['db']), False)
    return out


D = [dict(base[k], cands=[dict(c, slot=j) for j, c in enumerate(cs)], r4=False) for k, cs in zip(FD, zip(*[chain(r) for r in DBR]))]
for t in D:
    for c in t['cands']: c.setdefault('r4', False)
D = S.set_ctx(D)
WD = [S.select(t, prune=False, use_route=False) for t in D]
dit = []
for t, w in zip(D, WD):
    qv = ix._qvec(TR.pair_key('', t['q']))
    dit.append((None if qv is None else np.asarray(qv, dtype='float32'), t['db'], not w['ok'], etype(w['sql'], t['gold']) if not w['ok'] else None, -1))
print(f'  dev 首轮 {len(D)},数票错 {sum(not w["ok"] for w in WD)}(基率 {100 * sum(not w["ok"] for w in WD) / len(D):.1f}%);有向量 {sum(x[0] is not None for x in dit)}', flush=True)
fire_stats(dit, 'dev')
