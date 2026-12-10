#!/usr/bin/env python3
"""e289 执行核对链的 J5(零 GPU):对单链初稿(train = e284_base 的 e055fp,dev = e241 池 e055fp)逐轮做确定性核对,统计各核对项的开火率与开火时初稿出错率(train 测试库口径 / dev 官方)。
核对项:E 执行报错 / Z 结果为空 / C 计数问句多行或非数值 / O 单数问句("which one / what is the / who is the ... ?" 且无复数线索)多行 / V 字符串字面值不在所比较列的取值中 / J 连接进来的表其列未被用到。"""
import json, os, re, sqlite3, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e278_train_testsuite'), os.path.join(REPO, 'src/experiments/e163_first_error'), os.path.join(REPO, 'src/experiments/e275_em_canon')]
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sqlglot
from sqlglot import exp


def run(db, sql):
    p = os.path.join(REPO, 'data', 'sparc', 'database', db, db + '.sqlite')
    try:
        con = sqlite3.connect(f'file:{p}?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
        t0 = time.time(); con.set_progress_handler(lambda: 1 if time.time() - t0 > 5 else 0, 10000)
        cur = con.execute(sql); rows = cur.fetchmany(1001); cols = [d[0] for d in cur.description or []]; con.close(); return rows, cols
    except Exception: return None, None


def checks(a):
    sql, db, q = a
    out = set(); rows, cols = run(db, sql or '')
    ql = ' ' + q.lower() + ' '
    if rows is None: return a, {'E'}
    if not rows: out.add('Z')
    if re.search(r'\b(how many|number of|count)\b', ql) and (len(rows) > 1 or (rows and not all(isinstance(v, (int, float)) for v in rows[0]))): out.add('C')
    if re.search(r'^\s*(which one|what is the|who is the|which .{0,30} has the (most|least|highest|lowest))', q.lower()) and len(rows) > 1: out.add('O')
    try: ast = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: ast = None
    if ast is not None:
        import rules as RU
        tabs, tcols, pk, fk = RU._schema(db)
        p = os.path.join(REPO, 'data', 'sparc', 'database', db, db + '.sqlite')
        for s in ast.find_all(exp.Select):
            al = {(t.alias_or_name or t.name).lower(): t.name.lower() for t in s.find_all(exp.Table)}
            for cmp in list(s.find_all(exp.EQ)) + list(s.find_all(exp.Like)):
                l, r = cmp.left, cmp.right
                if isinstance(r, exp.Column) and isinstance(l, exp.Literal): l, r = r, l
                if not (isinstance(l, exp.Column) and isinstance(r, exp.Literal) and r.is_string): continue
                tn = al.get((l.table or '').lower()) or next((t for t in set(al.values()) if l.name.lower() in tcols.get(t, [])), None)
                if not tn: continue
                v = r.this.strip('%') if isinstance(cmp, exp.Like) else r.this
                try:
                    con = sqlite3.connect(f'file:{p}?mode=ro', uri=True)
                    op = 'LIKE' if isinstance(cmp, exp.Like) else '='
                    hit = con.execute(f'SELECT 1 FROM "{tn}" WHERE "{l.name}" {op} ? LIMIT 1', (r.this,)).fetchone(); con.close()
                    if not hit: out.add('V')
                except Exception: pass
            for jn in (s.args.get('joins') or []):
                tb = jn.this
                if not isinstance(tb, exp.Table): continue
                alias = (tb.alias_or_name or tb.name).lower(); tn = tb.name.lower()
                used = any(((c.table or '').lower() == alias or (not c.table and c.name.lower() in tcols.get(tn, []))) and c.find_ancestor(exp.Join) is not jn
                           for c in s.find_all(exp.Column) if c.find_ancestor(exp.Select) is s)
                if not used: out.add('J')
    return a, out


def main():
    TJ = __import__('tsjudge'); TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
    from first_error import ts
    sets = {'train': [t for t in map(json.loads, open(os.path.join(REPO, 'src/runs/e284_base/traces.jsonl')))],
            'dev': [t for t in map(json.loads, open(os.path.join(REPO, 'src/runs/e241_e215d_e055fp_lessonfirst/traces.jsonl')))]}
    for sp, T in sets.items():
        jobs = [(t['pred_sql'] or '', t['db_id'], t['question']) for t in T]
        with ProcessPoolExecutor(20) as ex: CK = dict(ex.map(checks, jobs, chunksize=16))
        ok_jobs = sorted({(t['pred_sql'] or '', t['gold'], t['db_id']) for t in T})
        if sp == 'train':
            with ProcessPoolExecutor(20) as ex: OK = {a: r[1] for a, r in ex.map(TJ.judge, ok_jobs, chunksize=8)}
        else:
            with ProcessPoolExecutor(20) as ex: OK = dict(zip(ok_jobs, map(bool, ex.map(ts, ok_jobs, chunksize=8))))
        c = Counter(); n = len(T); err = sum(not OK[(t['pred_sql'] or '', t['gold'], t['db_id'])] for t in T)
        for t in T:
            f = CK[(t['pred_sql'] or '', t['db_id'], t['question'])]; o = OK[(t['pred_sql'] or '', t['gold'], t['db_id'])]
            for x in f: c[(x, 'n')] += 1; c[(x, '错')] += not o
            if f: c[('任一', 'n')] += 1; c[('任一', '错')] += not o
        print(f'== {sp}:{n} 轮,初稿错误率 {100*err/n:.1f}%')
        for x in ('E', 'Z', 'C', 'O', 'V', 'J', '任一'):
            k = c[(x, 'n')]
            if k: print(f'   {x}:开火 {k}({100*k/n:.1f}%),开火时初稿错 {100*c[(x, "错")]/k:.1f}%')


if __name__ == '__main__':
    main()
