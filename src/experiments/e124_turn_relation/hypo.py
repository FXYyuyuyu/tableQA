#!/usr/bin/env python3
"""e124-④(对应用户提案③):追问轮的"承接假设"错判有多大?
把 gold 的承接关系(gold_t vs gold_{t-1})与候选的承接关系(cand_t vs cand_{t-1})做混淆表。
新增 replace 类:同表同投影,条件集合互不包含(= 用户说的"替换年份"而非"叠加")。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
from mtsql.data.loader import load_dialogues
import sqlglot
from sqlglot import exp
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
    conj = frozenset(x.sql().lower() for x in (w.this.flatten() if w and isinstance(w.this, exp.And) else ([w.this] if w else [])))
    grp = tuple(sorted(e.sql().lower() for e in (a.args.get('group').expressions if a.args.get('group') else [])))
    return dict(sel=sel, tabs=tabs, conj=conj, grp=grp, order=bool(a.args.get('order')), lim=bool(a.args.get('limit')),
                agg=any(list(e.find_all(exp.AggFunc)) for e in (a.args.get('expressions') or [])))
def rel(p, c):
    fp, fc = feats(parse(p)), feats(parse(c))
    if not fp or not fc: return 'unparsed'
    if fp['tabs'] != fc['tabs']: return 'switch'
    same_sel = fp['sel'] == fc['sel']; same_grp = fp['grp'] == fc['grp']
    sp, sc = fp['conj'], fc['conj']
    if same_sel and same_grp:
        if sc > sp: return 'refine(叠加条件)'
        if sc < sp: return 'relax(去条件)'
        if sc != sp: return 'replace(换条件)'
        if (fp['order'], fp['lim']) != (fc['order'], fc['lim']): return 'sort/limit'
        return 'same(原样)'
    if sp == sc and not same_sel: return 'proj(换投影)'
    if fc['agg'] != fp['agg'] or not same_grp: return 'aggregate'
    return 'mixed(多处同时改)'
def run(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, None
    rows = tuple(sorted(map(tuple, e.rows), key=repr))
    return a, ((rows, len(e.columns)))
jobs = sorted({(cand[rn][k], D[k[0]]['database_id']) for rn in TRUNS for k in cand[rn]}
              | {(d['interaction'][j]['query'], d['database_id']) for d in D for j in range(len(d['interaction']))})
with ProcessPoolExecutor(max_workers=24) as ex: EXE = dict(ex.map(run, jobs, chunksize=64))
conf = Counter(); acc = defaultdict(lambda: [0, 0]); gold_dist = Counter()
for di, d in enumerate(D):
    db = d['database_id']
    for j in range(1, len(d['interaction'])):
        gp, gc = d['interaction'][j-1]['query'], d['interaction'][j]['query']
        gr = rel(gp, gc); gold_dist[gr] += 1
        gs = EXE.get((gc, db))
        for rn in TRUNS:
            p, c = cand[rn].get((di, j-1)), cand[rn].get((di, j))
            if not p or not c: continue
            cr = rel(p, c); ok = (EXE.get((c, db)) == gs) if gs is not None else None
            if ok is None: continue
            conf[(gr, cr)] += 1
            acc[(gr, cr == gr)][0] += ok; acc[(gr, cr == gr)][1] += 1
tot = sum(conf.values())
print(f'=== gold 承接关系分布(train 追问轮 {sum(gold_dist.values())} 轮)===')
for k, v in gold_dist.most_common(): print(f'  {k:<18}{v:>6}  {100*v/sum(gold_dist.values()):5.1f}%')
print(f'\n=== 候选承接关系 vs gold 承接关系(候选-轮 {tot} 条)===')
print(f'{"gold 关系":<18}{"条数":>7}{"候选同类占比":>13}{"同类时正确率":>14}{"不同类时正确率":>15}{"差":>8}   最常被误判成')
for gr, n in gold_dist.most_common():
    tots = sum(v for (g, c), v in conf.items() if g == gr)
    if tots < 50: continue
    same = sum(v for (g, c), v in conf.items() if g == gr and c == gr)
    c1, n1 = acc[(gr, True)]; c0, n0 = acc[(gr, False)]
    wrong = Counter({c: v for (g, c), v in conf.items() if g == gr and c != gr})
    s1 = f'{100*c1/n1:.1f}%' if n1 else '—'; s0 = f'{100*c0/n0:.1f}%' if n0 else '—'
    dd = f'{100*c1/n1-100*c0/n0:+.1f}' if n1 and n0 else '—'
    print(f'  {gr:<18}{tots:>7}{100*same/tots:>12.1f}%{s1:>14}{s0:>15}{dd:>8}   ' + ', '.join(f'{k}:{v}' for k, v in wrong.most_common(3)))
print(f'\n整体:候选承接关系与 gold 同类 {100*sum(v for (g,c),v in conf.items() if g==c)/tot:.1f}%')
c1 = sum(acc[(g, True)][0] for g in gold_dist); n1 = sum(acc[(g, True)][1] for g in gold_dist)
c0 = sum(acc[(g, False)][0] for g in gold_dist); n0 = sum(acc[(g, False)][1] for g in gold_dist)
print(f'  同类时正确率 {100*c1/n1:.1f}%({n1} 条)  不同类时 {100*c0/n0:.1f}%({n0} 条)')
print(f'\n=== "替换 vs 叠加"专项 ===')
for a, b in (('replace(换条件)', 'refine(叠加条件)'), ('refine(叠加条件)', 'replace(换条件)')):
    n = conf[(a, b)]; tots = sum(v for (g, c), v in conf.items() if g == a)
    print(f'  gold={a} 但候选={b}: {n} 条 = 该类的 {100*n/max(tots,1):.1f}%')
