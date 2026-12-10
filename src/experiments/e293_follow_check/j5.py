#!/usr/bin/env python3
"""e293 J5(零 GPU):追问轮的两个新核对项是否指向错误。train = e284_base(e055fp 独立运行)追问轮,自造测试库口径;只用本链上一轮 SQL,不用 gold。
H 继承条件消失:上一轮 WHERE / HAVING 里 列-字面值 比较,本轮初稿不再出现(且初稿仍用到该列所在的表);
R 输出列改变:初稿执行结果的列名与上一轮不同。
另报 gold 自身在同一类轮次上"丢条件 / 改输出列"的比例,看核对项是否只是在标 gold 也常做的改动。"""
import json, os, sqlite3, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e278_train_testsuite')]
import sqlglot
from sqlglot import exp


def conds(sql):
    try: a = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None, set()
    out = set(); tabs = {t.name.lower() for t in a.find_all(exp.Table)}
    for c in a.find_all(exp.EQ, exp.Like, exp.GT, exp.LT, exp.GTE, exp.LTE, exp.NEQ):
        l, r = c.left, c.right
        if isinstance(r, exp.Column) and isinstance(l, exp.Literal): l, r = r, l
        if isinstance(l, exp.Column) and isinstance(r, exp.Literal): out.add((l.name.lower(), type(c).__name__, str(r.this).lower()))
    return tabs, out


def cols(sql, db):
    try:
        con = sqlite3.connect(f'file:{REPO}/data/sparc/database/{db}/{db}.sqlite?mode=ro', uri=True)
        cur = con.execute(sql); cur.fetchmany(1); c = tuple(d[0].lower() for d in cur.description or []); con.close(); return c
    except Exception: return None


def flag(a):
    prev, cur, db = a
    tp, cp = conds(prev); tc, cc = conds(cur)
    H = bool(cp and tc is not None and any(x not in cc for x in cp))
    pc, ccol = cols(prev, db), cols(cur, db)
    R = pc is not None and ccol is not None and pc != ccol
    return a, (H, R)


def main():
    import tsjudge as TJ
    TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
    T = {(t['dialog_id'], t['turn_id']): t for t in map(json.loads, open(os.path.join(REPO, 'src/runs/e284_base/traces.jsonl')))}
    fu = [(T[(d, j - 1)], t) for (d, j), t in T.items() if j > 0 and (d, j - 1) in T]
    jobs = sorted({(p['pred_sql'] or '', t['pred_sql'] or '', t['db_id']) for p, t in fu} | {(p['gold'], t['gold'], t['db_id']) for p, t in fu})
    with ProcessPoolExecutor(20) as ex: F = dict(ex.map(flag, jobs, chunksize=16))
    oj = sorted({(t['pred_sql'] or '', t['gold'], t['db_id']) for p, t in fu} | {(p['pred_sql'] or '', p['gold'], p['db_id']) for p, t in fu})
    with ProcessPoolExecutor(20) as ex: OK = {a: r[1] for a, r in ex.map(TJ.judge, oj, chunksize=8)}
    c = Counter(); n = len(fu)
    for p, t in fu:
        o = OK[(t['pred_sql'] or '', t['gold'], t['db_id'])]; po = OK[(p['pred_sql'] or '', p['gold'], p['db_id'])]
        H, R = F[(p['pred_sql'] or '', t['pred_sql'] or '', t['db_id'])]; gH, gR = F[(p['gold'], t['gold'], t['db_id'])]
        c['err'] += not o
        for k, v, g in (('H', H, gH), ('R', R, gR)):
            c[(k, 'gold')] += g
            if v:
                c[(k, 'n')] += 1; c[(k, 'err')] += not o; c[(k, 'prev_ok')] += po; c[(k, 'err_prev_ok')] += (not o) and po; c[(k, 'gold_too')] += g
    print(f'train 追问 {n} 轮(e284_base),初稿错 {100*c["err"]/n:.1f}%')
    for k, nm in (('H', '继承条件消失'), ('R', '输出列改变')):
        m = c[(k, 'n')]
        print(f'   {k} {nm}:开火 {m}({100*m/n:.1f}%),开火时初稿错 {100*c[(k, "err")]/max(m,1):.1f}%;上一轮本链答对时开火 {c[(k, "prev_ok")]},其中初稿错 {100*c[(k, "err_prev_ok")]/max(c[(k, "prev_ok")],1):.1f}%;'
              f'gold 同轮也有此改动 {100*c[(k, "gold_too")]/max(m,1):.1f}%(gold 全体追问 {100*c[(k, "gold")]/n:.1f}%)')


if __name__ == '__main__':
    main()
