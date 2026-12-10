#!/usr/bin/env python3
"""e111 区分实例生成器 v2(零模型):多次搜索极小区分实例,按"判官可靠的形态"择优。

与 e107 v1 相同:只用两个候选 SQL 与真实库;区分 = 内容上不同(至少一侧非空;列数相同比行集,列数不同比行数)。
v2 新增:
  1. 两种搜索:从种子整表出发分块删行(保留连表需要的关联行)+ v1 的随机小子集变异;
  2. 收集多个极小实例,按 (两侧都非空, 总行数, 外键违反数, NULL 数) 取最优 ——
     e111 阶段 0:判官在"一侧为空且 ≤2 行"的实例上均衡判准 80%,两侧都非空或 ≥3 行时接近随机。
与数据集无关:dev / train 调用方式相同,gold 不进入搜索。
"""
import json, os, random, re, sqlite3, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
_TABLES = {d['db_id']: d for d in json.load(open(os.path.join(ROOT, 'data', 'sparc', 'tables.json'), encoding='utf-8'))}


def db_path(db):
    return os.path.join(ROOT, 'data', 'sparc', 'database', db, db + '.sqlite')


def _fks(db):
    d = _TABLES.get(db)
    if not d:
        return []
    tn, cn = d['table_names_original'], d['column_names_original']
    return [(tn[cn[a][0]].lower(), cn[a][1].lower(), tn[cn[b][0]].lower(), cn[b][1].lower()) for a, b in d['foreign_keys']]


def table_names(sql):
    return set(re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)', (sql or '').lower()))


def fetch_seed(db, names, cap=60, seed=0):
    con = sqlite3.connect(f'file:{db_path(db)}?mode=ro', uri=True)
    con.text_factory = lambda b: b.decode(errors='ignore')
    real = {r[0].lower(): r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    rng = random.Random(seed)
    data = {}
    for n in sorted(names):
        if n not in real:
            continue
        tn = real[n]
        cols = [(r[1], r[2] or '') for r in con.execute(f'PRAGMA table_info("{tn}")')]
        rows = [list(r) for r in con.execute(f'SELECT * FROM "{tn}"').fetchall()]
        if len(rows) > cap:
            rows = rng.sample(rows, cap)
        data[tn] = (cols, rows)
    con.close()
    return data


def build(data, choose):
    con = sqlite3.connect(':memory:')
    for tn, (cols, _) in data.items():
        con.execute(f'CREATE TABLE "{tn}" (' + ', '.join('"' + c.replace('"', '""') + '" ' + ty for c, ty in cols) + ')')
        if choose.get(tn):
            con.executemany(f'INSERT INTO "{tn}" VALUES (' + ','.join('?' * len(cols)) + ')', choose[tn])
    return con


def sig(con, sql, timeout=2.0):
    try:
        t0 = time.time()
        con.set_progress_handler(lambda: 1 if time.time() - t0 > timeout else 0, 5000)
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = [tuple('' if v is None else str(v) for v in r) for r in cur.fetchall()]
        return (len(cols), len(rows), hash(tuple(sorted(rows))))
    except Exception:
        return None


def view(con, sql, cap=12):
    try:
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        return cols, [['NULL' if v is None else str(v) for v in r] for r in cur.fetchmany(cap)]
    except Exception:
        return [], []


def differs(a, b):
    if a is None or b is None or max(a[1], b[1]) == 0:
        return False
    return a[2] != b[2] if a[0] == b[0] else a[1] != b[1]


def fk_violations(db, data, choose):
    low = {tn.lower(): ([c.lower() for c, _ in data[tn][0]], choose.get(tn, [])) for tn in data}
    bad = 0
    for ct, cc, pt, pc in _fks(db):
        if ct not in low or pt not in low or cc not in low[ct][0] or pc not in low[pt][0]:
            continue
        ci, pi = low[ct][0].index(cc), low[pt][0].index(pc)
        parent = {str(r[pi]).strip() for r in low[pt][1]}
        bad += sum(1 for r in low[ct][1] if r[ci] is not None and str(r[ci]).strip() not in parent)
    return bad


def minimize(choose, test):
    """分块删行(每表 ddmin)后逐行删,直到再删一行就不再区分。"""
    choose = dict(choose)
    for tn in sorted(choose):
        n = 2
        while len(choose[tn]) >= 2:
            rows = choose[tn]
            size = max(1, len(rows) // n)
            for i in range(0, len(rows), size):
                cand = dict(choose); cand[tn] = rows[:i] + rows[i + size:]
                if test(cand):
                    choose = cand; n = max(n - 1, 2)
                    break
            else:
                if size == 1:
                    break
                n = min(len(rows), n * 2)
    changed = True
    while changed:
        changed = False
        for tn in sorted(choose):
            for i in range(len(choose[tn])):
                cand = dict(choose); cand[tn] = choose[tn][:i] + choose[tn][i + 1:]
                if test(cand):
                    choose = cand; changed = True
                    break
            if changed:
                break
    return choose


def search(db, sql_a, sql_b, dcols=(), tables=None, seed=0, dd_runs=4, rand_trials=120, want=8, time_budget=30.0):
    names = {n.lower() for n in (tables or (table_names(sql_a) | table_names(sql_b)))}
    try:
        data = fetch_seed(db, names, seed=seed)
    except Exception as e:
        return dict(ok=False, why=f'种子读取失败 {str(e)[:60]}')
    if not data:
        return dict(ok=False, why='无表')
    rng = random.Random(seed)
    t0 = time.time()
    dcols = {c.lower() for c in dcols}

    def test(choose):
        con = build(data, choose)
        a, b = sig(con, sql_a), sig(con, sql_b)
        con.close()
        return differs(a, b)

    found = {}

    def add(choose):
        key = tuple((tn, tuple(sorted(tuple('' if v is None else str(v) for v in r) for r in rows)))
                    for tn, rows in sorted(choose.items()))
        found.setdefault(key, choose)

    full = {tn: [list(r) for r in rows] for tn, (cols, rows) in data.items()}
    if test(full):
        for _ in range(dd_runs):
            add(minimize({tn: rng.sample(rows, len(rows)) for tn, rows in full.items()}, test))
            if time.time() - t0 > time_budget:
                break
    for trial in range(rand_trials):
        if time.time() - t0 > time_budget or len(found) >= want:
            break
        k = rng.choice([1, 2, 3, 5, 8])
        choose = {tn: [list(x) for x in rng.sample(rows, min(k, len(rows)))] for tn, (cols, rows) in data.items()}
        tabs = [tn for tn in choose if choose[tn]]
        mode = trial % 3
        if mode == 1 and tabs:
            tn = rng.choice(tabs); choose[tn].append(list(rng.choice(choose[tn])))
        elif mode == 2 and tabs:
            tn = rng.choice(tabs); cols = data[tn][0]
            idx = [i for i, (c, _) in enumerate(cols) if c.lower() in dcols] or list(range(len(cols)))
            row = rng.choice(choose[tn]); ci = rng.choice(idx); v = row[ci]; op = rng.random()
            if op < 0.25:
                row[ci] = None
            elif op < 0.5 and isinstance(v, (int, float)):
                row[ci] = v + rng.choice([-1, 1])
            else:
                row[ci] = rng.choice(data[tn][1])[ci]
        if test(choose):
            add(minimize(choose, test))
    if not found:
        return dict(ok=False, why='未找到')

    def describe(choose):
        con = build(data, choose)
        va, vb = view(con, sql_a), view(con, sql_b)
        con.close()
        rows = sum(len(v) for v in choose.values())
        nulls = sum(1 for v in choose.values() for r in v for x in r if x is None)
        one_empty = min(len(va[1]), len(vb[1])) == 0
        return dict(choose=choose, view_a=va, view_b=vb, rows=rows, nulls=nulls, one_empty=one_empty,
                    fk=fk_violations(db, data, choose))

    cands = [describe(c) for c in found.values()]
    best = min(cands, key=lambda d: (not d['one_empty'], d['rows'], d['fk'], d['nulls']))
    inst = {tn: ([c for c, _ in data[tn][0]], [['NULL' if v is None else str(v) for v in r] for r in rows])
            for tn, rows in best['choose'].items()}
    return dict(ok=True, inst=inst, view_a=best['view_a'], view_b=best['view_b'], rows=best['rows'],
                one_empty=best['one_empty'], fk=best['fk'], nulls=best['nulls'], n_found=len(cands),
                any_one_empty=any(d['one_empty'] for d in cands), secs=round(time.time() - t0, 2),
                _data=data, _choose=best['choose'])


def exec_on_instance(result, sql):
    """在 search 返回的最优实例上执行任意 SQL(测量用:gold 与实例的一致性)。"""
    con = build(result['_data'], result['_choose'])
    s = sig(con, sql)
    con.close()
    return s


def view_on_instance(result, sql, cap=12):
    """在最优实例上取任意 SQL 的结果表(测量 / 构造 train 少样本示例用)。"""
    con = build(result['_data'], result['_choose'])
    v = view(con, sql, cap)
    con.close()
    return v
