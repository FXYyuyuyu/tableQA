#!/usr/bin/env python3
"""e204 取值落列(用户第 3 点)J5,零 GPU,T1 池 train(官方口径)。
"值落错列":WHERE 中 col = / != '字面串'(非数字、非 LIKE),该串不在 col 的取值集合里,但精确(不分大小写)存在于
本 SQL 已涉及表的另一列(优先同表)。
(a) gold 上该现象的发生率(应近 0);胜出组 / 池内候选的发生率。
(b) 选择:胜出组代表落错列、票差 ≤g 内有不落错列的组 → 改选。
(c) 修复:把该条件的列换成含该值的列(同表直接换;他表需已在 FROM 中),执行成功才替换;对胜出组代表做,看 错→对 / 对→错。"""
import json, os, random, sqlite3, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks', 'src/experiments/e149_oracle_anatomy']
import j5 as J
from transform_probe import run, canon
from mtsql.common import db_path
import sqlglot
from sqlglot import exp

_DOM = {}


def domains(db):
    if db in _DOM: return _DOM[db]
    con = sqlite3.connect(f'file:{db_path("sparc", db)}?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
    D = {}
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        if t.lower().startswith('sqlite_'): continue
        for c in con.execute(f'PRAGMA table_info("{t}")').fetchall():
            try: vals = {str(v).strip().lower() for (v,) in con.execute(f'SELECT DISTINCT "{c[1]}" FROM "{t}" LIMIT 5000') if v is not None}
            except Exception: continue
            D[(t.lower(), c[1].lower())] = (t, c[1], vals)
    con.close(); _DOM[db] = D
    return D


def misattached(sql, db):
    """返回 [(列节点, 字面, 替代 (表, 列))…]:字面不在本列,但精确在已涉及表的另一列。"""
    try: t = sqlglot.parse_one(sql or '', read='sqlite')
    except Exception: return None
    if t is None: return None
    D = domains(db)
    alias = {}
    for tb in t.find_all(exp.Table):
        alias[(tb.alias_or_name or tb.name).lower()] = tb.name.lower()
    tabs = set(alias.values()); out = []
    for cmp_t in (exp.EQ, exp.NEQ):
        for node in t.find_all(cmp_t):
            l, r = node.left, node.right
            if isinstance(l, exp.Column) and isinstance(r, exp.Literal) and r.is_string: col, lit = l, r.this.strip()
            elif isinstance(r, exp.Column) and isinstance(l, exp.Literal) and l.is_string: col, lit = r, l.this.strip()
            else: continue
            try: float(lit); continue
            except Exception: pass
            cn = col.name.lower(); tn = alias.get((col.table or '').lower())
            owners = [tn] if tn else [x for x in tabs if (x, cn) in D]
            if not owners or any((o, cn) in D and lit.lower() in D[(o, cn)][2] for o in owners): continue
            if not any((o, cn) in D for o in owners): continue
            alt = [(x, c) for (x, c) in D if x in tabs and c != cn and lit.lower() in D[(x, c)][2]]
            alt.sort(key=lambda xc: (xc[0] not in owners,))
            if alt: out.append((col, lit, D[alt[0]][:2], owners[0] if owners else None))
    return out


def repair(sql, db):
    m = misattached(sql, db)
    if not m: return None
    t = sqlglot.parse_one(sql, read='sqlite')
    alias_of = {}
    for tb in t.find_all(exp.Table): alias_of.setdefault(tb.name.lower(), tb.alias_or_name or tb.name)
    for col, lit, (tt, cc), own in m:
        for node in t.find_all(exp.Column):
            if node.name.lower() == col.name.lower() and (node.table or '').lower() == (col.table or '').lower():
                node.set('this', exp.to_identifier(cc))
                if node.table: node.set('table', exp.to_identifier(alias_of.get(tt.lower(), tt)))
                break
    try: return t.sql(dialect='sqlite')
    except Exception: return None


def main():
    d = J.build('train'); keys = d['keys']; P = d['P']; META = d['META']
    dbs = sorted({META[k]['db'] for k in keys}); rng = random.Random(0); rng.shuffle(dbs); fold = {db: i % 5 for i, db in enumerate(dbs)}
    c = Counter()
    for k in keys:
        db = META[k]['db']
        c['gold 落错列'] += bool(misattached(META[k]['gold'], db))
        for n in P: c['候选落错列(条·轮)'] += bool(misattached(d['SQ'][(n, k)], db))
    print('## (a)', dict(c))
    for g in (1, 2, 8):
        w = l = f = 0; fn = [0] * 5
        for k in keys:
            gr = defaultdict(list)
            for n in P:
                if d['SIG'][(n, k)] is not None: gr[d['SIG'][(n, k)]].append(n)
            if len(gr) < 2: continue
            o = sorted(gr, key=lambda s: (-len(gr[s]), min(P.index(n) for n in gr[s])))
            rep = lambda s: max(gr[s], key=lambda n: (d['FORM'][(n, k)], -P.index(n)))
            if not misattached(d['SQ'][(rep(o[0]), k)], META[k]['db']): continue
            alts = [s for s in o[1:] if len(gr[o[0]]) - len(gr[s]) <= g and not misattached(d['SQ'][(rep(s), k)], META[k]['db'])]
            if not alts: continue
            f += 1; a, b = d['lab'](rep(o[0]), k), d['lab'](rep(alts[0]), k)
            w += b and not a; l += a and not b; fn[fold[META[k]['db']]] += (b and not a) - (a and not b)
        print(f'## (b) 选择 票差≤{g}:开火 {f} 改对 {w} / 改错 {l} 折 {fn}')
    # (c) 修复胜出组代表
    jobs = []; info = []
    for k in keys:
        gr = defaultdict(list)
        for n in P:
            if d['SIG'][(n, k)] is not None: gr[d['SIG'][(n, k)]].append(n)
        if not gr: continue
        win = max(gr, key=lambda s: (len(gr[s]), -min(P.index(n) for n in gr[s])))
        rep_ = max(gr[win], key=lambda n: (d['FORM'][(n, k)], -P.index(n)))
        new = repair(d['SQ'][(rep_, k)], META[k]['db'])
        if new: jobs.append((new, META[k]['db'])); jobs.append((META[k]['gold'], META[k]['db'])); info.append((k, rep_, new))
    with ProcessPoolExecutor(max_workers=16) as ex: RAW = dict(ex.map(run, jobs, chunksize=8))
    w = l = ok = 0
    for k, rep_, new in info:
        r = RAW[(new, META[k]['db'])]
        if r is None: continue
        ok += 1; g = RAW[(META[k]['gold'], META[k]['db'])]
        nv = g is not None and canon(r) == canon(g); ov = d['lab'](rep_, k)
        w += nv and not ov; l += ov and not nv
    print(f'## (c) 修复胜出代表:触发 {len(info)},执行成功 {ok},错→对 {w} / 对→错 {l}(新 SQL 判对用原库结果 = gold,未删 DISTINCT)')
    for k, rep_, new in info[:8]:
        print('  ', k, d['Q'][k][:60], '\n     原:', d['SQ'][(rep_, k)][:120], '\n     改:', new[:120])


if __name__ == '__main__':
    main()
