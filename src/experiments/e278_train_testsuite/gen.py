#!/usr/bin/env python3
"""e278 自造测试库生成器(仿官方 test-suite 副本的统计特征;评测用,可用 gold 字面值):
按原库建表语句建空库(SQLite 按声明执行约束,冲突行 INSERT OR IGNORE 跳过);每表行数对数均匀 [5,150];
取值 = 原库该列取值有放回抽样(自然产生重名 / 并列)+ gold 中与该列比较的字面值 + 数值 ±1 扰动;
外键列从父表已生成取值中抽(无孤立外键,同官方);不加 NULL。
用法:gen.py <split> <每库副本数> <输出目录> [库名,...]"""
import json, math, os, random, re, sqlite3, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src')]
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
import sqlglot
from sqlglot import exp
TB = {t['db_id']: t for t in json.load(open(os.path.join(REPO, 'data/sparc/tables.json')))}
ORIG = lambda db: os.path.join(REPO, 'data', 'sparc', 'database', db, db + '.sqlite')


def sql_literals(sqls):
    """任意 SQL 列表中与列比较的字面值:(表, 列) → 取值集合(推理时用候选 SQL,不碰 gold)。"""
    L = defaultdict(set)
    for q in sqls:
        try: a = sqlglot.parse_one((q or '').replace('"', "'"), read='sqlite')
        except Exception: continue
        if a is None: continue
        for s in a.find_all(exp.Select):
            al = {(x.alias_or_name or x.name).lower(): x.name.lower() for x in s.find_all(exp.Table)}
            for cmp in [n for T in (exp.EQ, exp.NEQ, exp.GT, exp.LT, exp.GTE, exp.LTE, exp.Like) for n in s.find_all(T)]:
                l, r = cmp.left, cmp.right
                if isinstance(r, exp.Column) and isinstance(l, exp.Literal): l, r = r, l
                if not (isinstance(l, exp.Column) and isinstance(r, exp.Literal)): continue
                tq = (l.table or '').lower(); tn = al.get(tq) if tq else (list(al.values())[0] if len(set(al.values())) == 1 else None)
                v = r.this
                if not r.is_string:
                    try: v = float(v) if '.' in v else int(v)
                    except ValueError: pass
                elif isinstance(cmp, exp.Like): v = v.strip('%')
                if tn: L[(tn, l.name.lower())].add(v)
    return L


def gold_literals(split):
    """(库, 表, 列) → gold 中与该列比较的字面值集合。"""
    L = defaultdict(set)
    for d in load_dialogues('sparc', split):
        db = d['database_id']
        for t in d['interaction']:
            try: a = sqlglot.parse_one(t['query'].replace('"', "'"), read='sqlite')
            except Exception: continue
            for s in a.find_all(exp.Select):
                al = {(x.alias_or_name or x.name).lower(): x.name.lower() for x in s.find_all(exp.Table)}
                for cmp in list(s.find_all(exp.EQ)) + list(s.find_all(exp.NEQ)) + list(s.find_all(exp.GT)) + list(s.find_all(exp.LT)) + list(s.find_all(exp.GTE)) + list(s.find_all(exp.LTE)) + list(s.find_all(exp.Like)):
                    l, r = cmp.left, cmp.right
                    if isinstance(r, exp.Column) and isinstance(l, exp.Literal): l, r = r, l
                    if not (isinstance(l, exp.Column) and isinstance(r, exp.Literal)): continue
                    tq = (l.table or '').lower(); tn = al.get(tq) if tq else (list(al.values())[0] if len(set(al.values())) == 1 else None)
                    v = r.this
                    if not r.is_string:
                        try: v = float(v) if '.' in v else int(v)
                        except ValueError: pass
                    elif isinstance(cmp, exp.Like): v = v.strip('%')
                    if tn: L[(db, tn, l.name.lower())].add(v)
    return L


def schema(db):
    t = TB[db]; tabs = t['table_names_original']
    fk = {}
    for a, b in t['foreign_keys']:
        ta, ca = t['column_names_original'][a]; tb, cb = t['column_names_original'][b]
        fk[(tabs[ta].lower(), ca.lower())] = (tabs[tb].lower(), cb.lower())
    return fk


_SRC = {}


def _source(db):
    if db in _SRC: return _SRC[db]
    src = sqlite3.connect(f'file:{ORIG(db)}?mode=ro', uri=True); src.text_factory = lambda b: b.decode(errors='ignore')
    ddl = [(n, s) for n, s in src.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall() if s]
    cols = {n: [r[1] for r in src.execute(f'PRAGMA table_info("{n}")').fetchall()] for n, _ in ddl}
    vals = {}
    for n, _ in ddl:
        for c in cols[n]:
            try: vals[(n.lower(), c.lower())] = [r[0] for r in src.execute(f'SELECT "{c}" FROM "{n}" WHERE "{c}" IS NOT NULL LIMIT 3000').fetchall()]
            except Exception: vals[(n.lower(), c.lower())] = []
    src.close(); _SRC[db] = (ddl, cols, vals); return _SRC[db]


def build(db, lits, seed, path=':memory:'):
    """按生成规则造一个副本,返回连接(path=':memory:' 时为内存库)。"""
    rng = random.Random(seed)
    ddl, cols, vals = _source(db)
    fk = schema(db)
    order, seen = [], set()
    def visit(n, stack=()):
        if n in seen or n in stack: return
        for c in cols[n]:
            p = fk.get((n.lower(), c.lower()))
            if p:
                pn = next((x for x, _ in ddl if x.lower() == p[0]), None)
                if pn and pn != n: visit(pn, stack + (n,))
        seen.add(n); order.append(n)
    for n, _ in ddl: visit(n)
    con = sqlite3.connect(path); con.text_factory = lambda b: b.decode(errors='ignore')
    for n, s in ddl:
        try: con.execute(s)
        except Exception: pass
    gen = defaultdict(list)
    for n in order:
        m = int(round(math.exp(rng.uniform(math.log(5), math.log(150)))))
        rows = []
        for _ in range(m):
            row = []
            for c in cols[n]:
                key = (n.lower(), c.lower()); p = fk.get(key)
                if p and gen.get(p): v = rng.choice(gen[p])
                else:
                    pool = vals.get(key) or []; L = sorted(lits.get(key, ()), key=repr)   # 排序:集合遍历顺序随进程哈希种子变化,不排序则同种子不可复现
                    u = rng.random()
                    if L and u < 0.15: v = rng.choice(L)
                    elif pool: v = rng.choice(pool)
                    elif L: v = rng.choice(L)
                    else: v = rng.randint(1, 100)
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and rng.random() < 0.1: v = v + rng.choice([-1, 1])
                row.append(v)
            rows.append(row)
        q = f'INSERT OR IGNORE INTO "{n}" VALUES ({",".join("?" * len(cols[n]))})'
        for r in rows:
            try: con.execute(q, r)
            except Exception: pass
        con.commit()
        for c in cols[n]:
            try: gen[(n.lower(), c.lower())] = [x[0] for x in con.execute(f'SELECT "{c}" FROM "{n}"').fetchall()]
            except Exception: pass
    return con


def make(args):
    db, k, seed, out, lits = args
    path = os.path.join(out, db, f'{db}_g{k}.sqlite'); os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path): os.remove(path)
    build(db, lits, f'{db}-{k}-{seed}', path).close()
    return path


def _make_old(args):
    db, k, seed, out, lits = args
    rng = random.Random(f'{db}-{k}-{seed}')
    src = sqlite3.connect(f'file:{ORIG(db)}?mode=ro', uri=True); src.text_factory = lambda b: b.decode(errors='ignore')
    ddl = [(n, s) for n, s in src.execute("SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall() if s]
    cols = {n: [r[1] for r in src.execute(f'PRAGMA table_info("{n}")').fetchall()] for n, _ in ddl}
    vals = {}
    for n, _ in ddl:
        for c in cols[n]:
            try: vals[(n.lower(), c.lower())] = [r[0] for r in src.execute(f'SELECT "{c}" FROM "{n}" WHERE "{c}" IS NOT NULL LIMIT 3000').fetchall()]
            except Exception: vals[(n.lower(), c.lower())] = []
    src.close()
    fk = schema(db)
    # 拓扑序:父表先
    order, seen = [], set()
    def visit(n, stack=()):
        if n in seen or n in stack: return
        for c in cols[n]:
            p = fk.get((n.lower(), c.lower()))
            if p:
                pn = next((x for x, _ in ddl if x.lower() == p[0]), None)
                if pn and pn != n: visit(pn, stack + (n,))
        seen.add(n); order.append(n)
    for n, _ in ddl: visit(n)
    path = os.path.join(out, db, f'{db}_g{k}.sqlite'); os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path): os.remove(path)
    con = sqlite3.connect(path)
    for n, s in ddl:
        try: con.execute(s)
        except Exception: pass
    gen = defaultdict(list)                      # (表, 列) → 已插入取值
    for n in order:
        m = int(round(math.exp(rng.uniform(math.log(5), math.log(150)))))
        rows = []
        for _ in range(m):
            row = []
            for c in cols[n]:
                key = (n.lower(), c.lower()); p = fk.get(key)
                if p and gen.get(p):
                    v = rng.choice(gen[p])
                else:
                    pool = vals.get(key) or []; L = sorted(lits.get(key, ()), key=repr)   # 排序:集合遍历顺序随进程哈希种子变化,不排序则同种子不可复现
                    u = rng.random()
                    if L and u < 0.15: v = rng.choice(L)
                    elif pool: v = rng.choice(pool)
                    elif L: v = rng.choice(L)
                    else: v = rng.randint(1, 100)
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and rng.random() < 0.1: v = v + rng.choice([-1, 1])
                row.append(v)
            rows.append(row)
        q = f'INSERT OR IGNORE INTO "{n}" VALUES ({",".join("?" * len(cols[n]))})'
        for r in rows:
            try: con.execute(q, r)
            except Exception: pass
        con.commit()
        for c in cols[n]:
            try: gen[(n.lower(), c.lower())] = [x[0] for x in con.execute(f'SELECT "{c}" FROM "{n}"').fetchall()]
            except Exception: pass
    con.close()
    return path


if __name__ == '__main__':
    split, K, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    L = gold_literals(split)
    dbs = sys.argv[4].split(',') if len(sys.argv) > 4 else sorted({d['database_id'] for d in load_dialogues('sparc', split)})
    jobs = [(db, k, 0, out, {(t, c): v for (d, t, c), v in L.items() if d == db}) for db in dbs for k in range(K)]
    with ProcessPoolExecutor(20) as ex: P = list(ex.map(make, jobs, chunksize=2))
    print(f'生成 {len(P)} 个副本({len(dbs)} 库 × {K})→ {out}')
