#!/usr/bin/env python3
"""e124 v2:修正 v1 的定义缺陷(聚合输出下 refine 改的是**值**不是行集),
并补两个用法:① 只在"行范围型输出"上判矛盾 ② 声称关系的池内共识(离群者是否更常错)。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
from mtsql.data.loader import load_dialogues
import sqlglot
from sqlglot import exp
HERE = os.path.dirname(os.path.abspath(__file__))
D = load_dialogues('sparc', 'train')
TRUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020', 'e038c_train_e005', 'e031_e014_train']
cand = defaultdict(dict)
for rn in TRUNS:
    for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); cand[rn][(int(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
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
    aggout = any(list(e.find_all(exp.AggFunc)) for e in (a.args.get('expressions') or []))
    return dict(sel=sel, tabs=tabs, conj=conj, grp=grp, order=bool(a.args.get('order')),
                lim=bool(a.args.get('limit')), aggout=aggout, grp_on=bool(grp))
def claim(p, c):
    fp, fc = feats(parse(p)), feats(parse(c))
    if not fp or not fc: return 'unparsed', False
    rowscope = not (fp['aggout'] or fc['aggout'] or fp['grp_on'] or fc['grp_on'])
    if fp['tabs'] != fc['tabs']: return 'switch', rowscope
    same_rest = fp['sel'] == fc['sel'] and fp['grp'] == fc['grp']
    sp, sc = set(fp['conj']), set(fc['conj'])
    if same_rest and sc > sp: return 'refine', rowscope
    if same_rest and sc < sp: return 'relax', rowscope
    if fp['conj'] == fc['conj'] and fp['grp'] == fc['grp']:
        if set(fc['sel']) > set(fp['sel']): return 'extend_col', rowscope
        if set(fc['sel']) < set(fp['sel']): return 'narrow_col', rowscope
        if (fp['order'], fp['lim']) != (fc['order'], fc['lim']): return 'sort', rowscope
    if (fc['aggout'] and not fp['aggout']) or (fc['grp_on'] and not fp['grp_on']): return 'aggregate', rowscope
    return 'other', rowscope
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
jobs = sorted({(x[3], x[5]) for x in PAIRS} | {(x[4], x[5]) for x in PAIRS}
              | {(d['interaction'][j]['query'], d['database_id']) for d in D for j in range(len(d['interaction']))})
with ProcessPoolExecutor(max_workers=24) as ex: EXE = dict(ex.map(run, jobs, chunksize=64))
print(f'追问轮候选对 {len(PAIRS)},执行 {len(jobs)} 条', flush=True)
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
    sa = {tuple(r[i] for i in ia) for r in ra}; sb = {tuple(r[i] for i in ib) for r in rb}
    if sa == sb:
        if len(ra) == len(rb) and set(cb) > set(ca): return 'same_rows_col_ext'
        return 'identical_rows' if len(ra) == len(rb) else 'same_set_diff_mult'
    if sb < sa: return 'row_subset'
    if sb > sa: return 'row_superset'
    return 'disjoint' if not (sa & sb) else 'overlap'
EXPECT = {'refine': {'row_subset', 'identical_rows', 'same_rows_col_ext', 'same_set_diff_mult', 'both_empty'},
          'relax': {'row_superset', 'identical_rows', 'same_set_diff_mult', 'same_rows_col_ext', 'p_empty', 'both_empty'},
          'extend_col': {'same_rows_col_ext', 'identical_rows', 'same_set_diff_mult', 'both_empty'},
          'narrow_col': {'identical_rows', 'same_set_diff_mult', 'row_subset', 'same_rows_col_ext', 'both_empty'},
          'sort': {'identical_rows', 'same_set_diff_mult', 'row_subset', 'same_rows_col_ext', 'both_empty'}}
GOLD = {(di, j): (t['query'], d['database_id']) for di, d in enumerate(D) for j, t in enumerate(d['interaction'])}
def correct(c, di, j):
    g, db = GOLD[(di, j)]
    a, b = EXE.get((c, db)), EXE.get((g, db))
    if a is None or b is None: return None
    return (Counter(a[1]), len(a[0])) == (Counter(b[1]), len(b[0]))
rec = []
for rn, di, j, p, c, db in PAIRS:
    cl, rs = claim(p, c); sh = shape(p, c, db); ok = correct(c, di, j)
    if ok is None: continue
    rec.append(dict(rn=rn, di=di, j=j, cl=cl, sh=sh, rs=rs, ok=ok, empty=(sh == 'c_empty')))
tot = len(rec); base = 100 * sum(r['ok'] for r in rec) / tot
print(f'\n=== v2:只在"行范围型输出"(两侧都无聚合/分组)上判矛盾 ===\n基率 {base:.1f}%(共 {tot} 条)')
def report(tag, pred):
    f = [r for r in rec if pred(r)]
    if not f: print(f'  {tag:<34} 开火 0'); return
    a = 100 * sum(r['ok'] for r in f) / len(f)
    rest = [r for r in rec if not pred(r)]
    b = 100 * sum(r['ok'] for r in rest) / len(rest)
    print(f'  {tag:<34} 开火 {len(f):>5}({100*len(f)/tot:4.1f}%)  开火者正确 {a:5.1f}%  其余 {b:5.1f}%  差 {a-b:+6.1f}')
report('v1 规则(不分聚合)', lambda r: r['cl'] in EXPECT and r['sh'] not in EXPECT[r['cl']] and r['sh'] not in ('err', 'no_common_col', 'c_empty'))
report('v2 规则(仅行范围型输出)', lambda r: r['rs'] and r['cl'] in EXPECT and r['sh'] not in EXPECT[r['cl']] and r['sh'] not in ('err', 'no_common_col', 'c_empty'))
report('单独:refine 后结果为空', lambda r: r['cl'] == 'refine' and r['empty'])
report('单独:任何承接后结果为空', lambda r: r['empty'])
report('单独:声称 refine 实际 disjoint(行范围)', lambda r: r['rs'] and r['cl'] == 'refine' and r['sh'] == 'disjoint')
report('单独:声称 extend_col 实际行数变了', lambda r: r['cl'] == 'extend_col' and r['sh'] not in EXPECT['extend_col'] and r['sh'] != 'err')
report('单独:声称 relax 实际非超集', lambda r: r['cl'] == 'relax' and r['sh'] not in EXPECT['relax'] and r['sh'] != 'err')
report('单独:主题切换(声称 switch)', lambda r: r['cl'] == 'switch')
print('\n=== 承接关系的池内共识:某候选的声称关系与多数路线不同 ===')
byturn = defaultdict(list)
for r in rec: byturn[(r['di'], r['j'])].append(r)
out = defaultdict(lambda: [0, 0])
for k, rs in byturn.items():
    if len(rs) < 3: continue
    cc = Counter(r['cl'] for r in rs); top, ntop = cc.most_common(1)[0]
    for r in rs:
        key = 'majority' if r['cl'] == top else ('outlier(唯一)' if cc[r['cl']] == 1 else 'minority')
        out[key][0] += r['ok']; out[key][1] += 1
for k in ('majority', 'minority', 'outlier(唯一)'):
    c, n = out[k]
    if n: print(f'  {k:<16} {n:>6} 条  正确率 {100*c/n:5.1f}%')
nun = sum(1 for k, rs in byturn.items() if len({r["cl"] for r in rs}) == 1)
print(f'  五路线声称关系完全一致的轮次占 {100*nun/len(byturn):.1f}%')
json.dump(rec, open(f'{HERE}/increment2_train.json', 'w'))
print('\n写出 increment2_train.json')
