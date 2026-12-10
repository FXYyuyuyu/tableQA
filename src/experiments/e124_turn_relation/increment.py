#!/usr/bin/env python3
"""e124(用户提案②)跨轮"结果增量一致性":候选相对自己上一轮 SQL 的**声称承接关系**(AST 差分)
与**实际结果增量形状**(执行对比)是否矛盾。train 上先算基率/开火率/精度(J5)。"""
import json, os, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.')
sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
from mtsql.data.loader import load_dialogues
import sqlglot
from sqlglot import exp
D = load_dialogues('sparc', 'train')
TRUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020', 'e038c_train_e005', 'e031_e014_train']
cand = defaultdict(dict)
for rn in TRUNS:
    p = f'src/runs/{rn}/traces.jsonl'
    if not os.path.exists(p): continue
    for l in open(p, encoding='utf-8'):
        t = json.loads(l); cand[rn][(int(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
TRUNS = [r for r in TRUNS if cand[r]]
print(f'路线 {len(TRUNS)},每路线轮数 ' + ', '.join(f'{r}:{len(cand[r])}' for r in TRUNS), flush=True)

def parse(s):
    try: return sqlglot.parse_one(s, read='sqlite')
    except Exception: return None
def feats(a):
    if a is None: return None
    sel = tuple(sorted(e.sql().lower() for e in (a.args.get('expressions') or [])))
    tabs = tuple(sorted({t.name.lower() for t in a.find_all(exp.Table)}))
    w = a.args.get('where')
    conj = tuple(sorted(x.sql().lower() for x in (w.this.flatten() if w and isinstance(w.this, exp.And) else ([w.this] if w else []))))
    grp = tuple(sorted(e.sql().lower() for e in (a.args.get('group').expressions if a.args.get('group') else [])))
    order = bool(a.args.get('order')); lim = bool(a.args.get('limit'))
    agg = bool(list(a.find_all(exp.AggFunc)))
    return dict(sel=sel, tabs=tabs, conj=conj, grp=grp, order=order, lim=lim, agg=agg)
def claim(p, c):
    fp, fc = feats(parse(p)), feats(parse(c))
    if not fp or not fc: return 'unparsed'
    if fp['tabs'] != fc['tabs']: return 'switch'
    same_rest = fp['sel'] == fc['sel'] and fp['grp'] == fc['grp']
    sp, sc = set(fp['conj']), set(fc['conj'])
    if same_rest and sc > sp: return 'refine'
    if same_rest and sc < sp: return 'relax'
    if fp['conj'] == fc['conj'] and fp['grp'] == fc['grp']:
        if set(fc['sel']) > set(fp['sel']): return 'extend_col'
        if set(fc['sel']) < set(fp['sel']): return 'narrow_col'
        if fp['sel'] != fc['sel'] and (fp['order'], fp['lim']) != (fc['order'], fc['lim']): return 'sort'
        if fp['sel'] == fc['sel'] and (fp['order'], fp['lim']) != (fc['order'], fc['lim']): return 'sort'
    if (fc['agg'] and not fp['agg']) or (fc['grp'] and not fp['grp']): return 'aggregate'
    return 'other'
def run(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, None
    return a, (tuple(c.lower() for c in e.columns), tuple(map(tuple, e.rows)))
PAIRS = []
for di, d in enumerate(D):
    for j in range(1, len(d['interaction'])):
        for rn in TRUNS:
            p, c = cand[rn].get((di, j - 1)), cand[rn].get((di, j))
            if p and c: PAIRS.append((rn, di, j, p, c, d['database_id']))
print(f'追问轮候选对 {len(PAIRS)}', flush=True)
jobs = sorted({(x[3], x[5]) for x in PAIRS} | {(x[4], x[5]) for x in PAIRS}
              | {(d['interaction'][j]['query'], d['database_id']) for d in D for j in range(len(d['interaction']))})
print(f'需执行 {len(jobs)} 条 SQL', flush=True)
with ProcessPoolExecutor(max_workers=24) as ex: EXE = dict(ex.map(run, jobs, chunksize=64))
print('执行完毕', flush=True)
def shape(p, c, db):
    a, b = EXE.get((p, db)), EXE.get((c, db))
    if a is None or b is None: return 'err'
    (ca, ra), (cb, rb) = a, b
    if not ra and not rb: return 'both_empty'
    if not rb: return 'c_empty'
    if not ra: return 'p_empty'
    common = [x for x in ca if x in cb]
    if not common: return 'no_common_col'
    ia = [ca.index(x) for x in common]; ib = [cb.index(x) for x in common]
    A = Counter(tuple(r[i] for i in ia) for r in ra); B = Counter(tuple(r[i] for i in ib) for r in rb)
    sa, sb = set(A), set(B)
    if sa == sb:
        if len(ra) == len(rb) and set(cb) > set(ca): return 'same_rows_col_ext'
        if len(ra) == len(rb): return 'identical_rows'
        return 'same_set_diff_mult'
    if sb < sa: return 'row_subset'
    if sb > sa: return 'row_superset'
    if not (sa & sb): return 'disjoint'
    return 'overlap'
EXPECT = {'refine': {'row_subset', 'identical_rows', 'same_rows_col_ext', 'same_set_diff_mult', 'c_empty', 'both_empty'},
          'relax': {'row_superset', 'identical_rows', 'same_set_diff_mult', 'same_rows_col_ext', 'p_empty', 'both_empty'},
          'extend_col': {'same_rows_col_ext', 'identical_rows', 'same_set_diff_mult', 'both_empty'},
          'narrow_col': {'identical_rows', 'same_set_diff_mult', 'row_subset', 'same_rows_col_ext', 'both_empty'},
          'sort': {'identical_rows', 'same_set_diff_mult', 'row_subset', 'same_rows_col_ext', 'both_empty'}}
GOLD = {}
for di, d in enumerate(D):
    for j, t in enumerate(d['interaction']): GOLD[(di, j)] = (t['query'], d['database_id'])
def correct(c, di, j):
    g, db = GOLD[(di, j)]
    a, b = EXE.get((c, db)), EXE.get((g, db))
    if a is None or b is None: return None
    return (Counter(a[1]), len(a[0])) == (Counter(b[1]), len(b[0]))
tab = defaultdict(Counter); acc = defaultdict(lambda: [0, 0])
rows = []
for rn, di, j, p, c, db in PAIRS:
    cl = claim(p, c); sh = shape(p, c, db); ok = correct(c, di, j)
    if ok is None: continue
    tab[cl][sh] += 1
    contra = cl in EXPECT and sh not in EXPECT[cl] and sh not in ('err', 'no_common_col')
    acc[(cl, contra)][0] += ok; acc[(cl, contra)][1] += 1
    rows.append((rn, di, j, cl, sh, contra, ok))
tot = len(rows); base = 100 * sum(r[6] for r in rows) / tot
fired = [r for r in rows if r[5]]
print(f'\n=== 总体(train 追问轮候选 {tot} 条)===\n  基率正确 {base:.1f}%   开火(声称与实际矛盾) {len(fired)} 条 = {100*len(fired)/tot:.1f}%'
      f'   开火者正确率 {100*sum(r[6] for r in fired)/max(len(fired),1):.1f}%')
print(f'\n{"声称关系":<12}{"条数":>7}{"占比":>7}{"正确率":>8}   {"矛盾数":>7}{"矛盾者正确率":>13}{"不矛盾者正确率":>14}{"差":>7}')
for cl in sorted(tab, key=lambda k: -sum(tab[k].values())):
    n = sum(tab[cl].values()); ct, nt = acc[(cl, True)]; cf, nf = acc[(cl, False)]
    s1 = f'{100*ct/nt:.1f}%' if nt else '—'; s2 = f'{100*cf/nf:.1f}%' if nf else '—'
    d = f'{100*ct/nt-100*cf/nf:+.1f}' if nt and nf else '—'
    print(f'{cl:<14}{n:>7}{100*n/tot:>6.1f}%{100*(ct+cf)/max(n,1):>7.1f}%   {nt:>7}{s1:>13}{s2:>14}{d:>7}')
print('\n=== 声称关系 × 实际增量形状(前 6 类)===')
for cl in sorted(tab, key=lambda k: -sum(tab[k].values()))[:6]:
    tot_c = sum(tab[cl].values())
    print(f'  {cl:<12} ' + '  '.join(f'{s}:{n}({100*n/tot_c:.0f}%)' for s, n in tab[cl].most_common(6)))
json.dump([[r[0], r[1], r[2], r[3], r[4], r[5], r[6]] for r in rows], open(f'{os.path.dirname(os.path.abspath(__file__))}/increment_train.json', 'w'))
print('\n写出 increment_train.json')
