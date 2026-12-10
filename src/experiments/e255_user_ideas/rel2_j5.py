#!/usr/bin/env python3
"""e255 补:(a) 第 4 点 R-col / R-dis 候选级剔除模拟(上一轮 = 池上一轮多数答案的结果);(b) 第 6 点"别名挂错表"修复:
no such column: X.c 且 c 只存在于本查询 FROM 中的某一张表 → 改挂到该表(别名);统计可执行数 / 答对数 / 池投票赢输。用法:rel2_j5.py train|dev"""
import json, os, re, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e255_user_ideas', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'train'
sys.argv = sys.argv[:1] + [SPLIT]
from mtsql.common import bootstrap_paths; bootstrap_paths()
import rel_schema_j5 as RS, sync_run as SR
import sqlglot
from sqlglot import exp
if SPLIT == 'train':
    import nodistinct as N
    from transform_probe import canon
    okf = lambda s, g, db: (lambda p, q: p is not None and q is not None and canon(p) == canon(q))(N.job((s or '', db))[1], N.job((g, db))[1])
else:
    from first_error import ts
    okf = lambda s, g, db: bool(ts((s or '', g, db)))
T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in RS.POOL]
keys = sorted(T[0], key=lambda k: (int(k[0]), k[1]))


def requalify(sql, db, err):
    m = re.search(r'no such column: (\w+)\.(\w+)', err)
    if not m: return None
    al, col = m.group(1), m.group(2)
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    tabs = {(tb.alias_or_name or tb.name): tb.name for tb in t.find_all(exp.Table)}
    TBd = RS.TB[db]; names = [x.lower() for x in TBd['table_names_original']]
    has = [a for a, n in tabs.items() if n.lower() in names and any(ti == names.index(n.lower()) and c.lower() == col.lower() for ti, c in TBd['column_names_original'])]
    if len(set(has)) != 1: return None
    return re.sub(rf'\b{re.escape(al)}\.{re.escape(col)}\b', f'{has[0]}.{col}', sql)


def vote(sqls, db):
    grp = {}
    for i, s in enumerate(sqls):
        g = SR.sig(s, db, 'sparc')
        if g is not None: grp.setdefault(g, []).append(i)
    if not grp: return 0, None
    w = max(grp, key=lambda x: (len(grp[x]), -min(grp[x]))); return min(grp[w]), w


C = Counter(); repl = {}
for k in keys:
    db = T[0][k]['db_id']
    for c in range(8):
        s = T[c][k]['pred_sql'] or ''; st, err, _, _ = RS.rows(s, db)
        if st != 'ok' and 'no such column' in err:
            s2 = requalify(s, db, err)
            if s2 and RS.rows(s2, db)[0] == 'ok': repl[(c, k)] = s2; C['修复可执行'] += 1; C['修复答对'] += okf(s2, T[0][k]['gold'], db)
w = l = 0
for k in keys:
    db = T[0][k]['db_id']; s0 = [T[c][k]['pred_sql'] or '' for c in range(8)]; s1 = [repl.get((c, k), s0[c]) for c in range(8)]
    if s1 == s0: continue
    a, _ = vote(s0, db); b, _ = vote(s1, db)
    oa, ob = okf(s0[a], T[0][k]['gold'], db), okf(s1[b], T[0][k]['gold'], db); w += ob and not oa; l += oa and not ob
print(f'== {SPLIT} 第 6 点 别名挂错表修复:可执行 {C["修复可执行"]},答对 {C["修复答对"]};池投票 赢/输 {w}/{l}')
# 第 4 点 R-col / R-dis 剔除
for name, rx, idx in (('R-col', RS.COL, 2), ('R-dis', RS.DIS, 1)):
    w = l = fire = fw = 0
    for k in keys:
        if k[1] == 0 or not rx.search(T[0][k]['question']): continue
        db = T[0][k]['db_id']; pk = (k[0], k[1] - 1)
        pa, _ = vote([T[c][pk]['pred_sql'] or '' for c in range(8)], db); ps = T[pa][pk]['pred_sql']
        p = RS.rows(ps, db)
        if p[0] != 'ok': continue
        s0 = [T[c][k]['pred_sql'] or '' for c in range(8)]; alive = []
        for c in range(8):
            r = RS.rows(s0[c], db)
            bad = r[0] == 'ok' and r[2] and not RS.rel((r[2], r[3]), (p[2], p[3]))[idx]
            if bad: fire += 1; fw += not okf(s0[c], T[0][k]['gold'], db)
            else: alive.append(c)
        if not alive or len(alive) == 8: continue
        a, _ = vote(s0, db); b_i, _ = vote([s0[c] for c in alive], db); b = alive[b_i]
        oa, ob = okf(s0[a], T[0][k]['gold'], db), okf(s0[b], T[0][k]['gold'], db); w += ob and not oa; l += oa and not ob
    print(f'== {SPLIT} 第 4 点 {name}:剔除候选 {fire} 个(其中本就答错 {fw},{100*fw/max(fire,1):.0f}%);池投票 赢/输 {w}/{l}')
