#!/usr/bin/env python3
"""e265 J5(只用 gold):首轮 gold 写 `SELECT *` 的比例 与 可观察量(主表列数、有无 WHERE / JOIN、问句模板)的关系;train 全部 3030 首轮,按库统计稳定性。
dev 只在规则定下后看一次(--dev)。"""
import json, os, sys, re
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e249_how_oracle']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
import proj_j5 as PJ
import sqlglot
from sqlglot import exp
SPLIT = 'dev' if '--dev' in sys.argv else 'train'
tables = {d['db_id']: d for d in json.load(open('data/sparc/tables.json'))} if os.path.exists('data/sparc/tables.json') else None
if tables is None:
    import glob; p = glob.glob('**/sparc/tables.json', recursive=True)[0]; tables = {d['db_id']: d for d in json.load(open(p))}


def ncols(db, tab):
    d = tables[db]; names = [t.lower() for t in d['table_names_original']]
    if tab.lower() not in names: return None
    i = names.index(tab.lower()); return sum(1 for t, c in d['column_names_original'] if t == i)


def feat(sql, db):
    try: a = sqlglot.parse_one(sql.replace('"', "'"), read='sqlite')
    except Exception: return None
    sel = a if isinstance(a, exp.Select) else a.find(exp.Select)
    if sel is None or a.find(exp.Union) or a.find(exp.Except) or a.find(exp.Intersect): return None
    if sel.args.get('group') or any(isinstance(e, exp.AggFunc) or e.find(exp.AggFunc) for e in sel.expressions): return None
    frm = sel.args.get('from') or sel.args.get('from_')
    if frm is None or not isinstance(frm.this, exp.Table): return None
    joins = bool(sel.args.get('joins')); w = sel.args.get('where') is not None; o = sel.args.get('order') is not None
    return dict(star=any(isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)) for e in sel.expressions),
                w=ncols(db, frm.this.name), join=joins, where=w, order=o)


D = load_dialogues('sparc', SPLIT)
rows = []
for d in D:
    t0 = d['interaction'][0]; f = feat(t0['query'], d['database_id'])
    if f and f['w']: rows.append((d['database_id'], t0['utterance'], f))
print(f'{SPLIT}:首轮 {len(D)},可分析(单主表、无聚合 / 分组 / 集合)= {len(rows)};其中 gold 写 * {100*sum(r[2]["star"] for r in rows)/len(rows):.1f}%')
for name, cond in [('主表列数 ≤ 3', lambda f: f['w'] <= 3), ('4–6', lambda f: 4 <= f['w'] <= 6), ('7–10', lambda f: 7 <= f['w'] <= 10), ('> 10', lambda f: f['w'] > 10),
                   ('无 JOIN', lambda f: not f['join']), ('有 JOIN', lambda f: f['join']), ('有 WHERE', lambda f: f['where']), ('有 ORDER', lambda f: f['order'])]:
    s = [r for r in rows if cond(r[2])]
    if not s: continue
    by = defaultdict(list)
    for db, q, f in s: by[db].append(f['star'])
    rates = sorted(100 * sum(v) / len(v) for v in by.values() if len(v) >= 3)
    print(f'  {name:<12} n={len(s):>4} gold * {100*sum(r[2]["star"] for r in s)/len(s):5.1f}%  | 按库(≥3)中位 {rates[len(rates)//2] if rates else float("nan"):.0f}% 四分位 [{rates[len(rates)//4] if rates else 0:.0f}, {rates[3*len(rates)//4] if rates else 0:.0f}] 库数 {len(rates)}')
pat = re.compile(r'^(show|list|find|what are|which|give|return|tell)\b', re.I)
s = [r for r in rows if pat.match(r[1].strip())]
print(f'  祈使/列举句式 n={len(s)} gold * {100*sum(r[2]["star"] for r in s)/max(len(s),1):.1f}%')
