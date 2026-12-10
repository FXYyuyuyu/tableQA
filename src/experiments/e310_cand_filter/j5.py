#!/usr/bin/env python3
"""e310 逐候选的"明显错误"过滤(用户:先剪掉明显错误的候选,再选择)。每条约束在 train / dev 上报:
gold 自身违反率;候选违反数与违反时 TS 错率;违反候选置空(不参与投票,全违反则保留)后复刻栈(不剪枝)的 QM / 整段 与 赢 / 输。
train 自造测试库口径(em_class),dev 官方。约束只用问句与原库执行结果 / SQL 结构,不用 gold。"""
import os, re, sqlite3, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e286_em_select'),
                os.path.join(REPO, 'src/experiments/e292_exec_veto')]
import sqlglot
from sqlglot import exp
COUNTQ = re.compile(r'^\s*(how many|count\b|what is the (total )?number of|what\'s the number of|number of|find the number of|give the number of|tell me the number of)', re.I)
GROUPW = re.compile(r'\b(each|every|per|by|respectively|for all|group|various|different)\b', re.I)
SUPQ = re.compile(r'\b(most|least|highest|lowest|largest|smallest|biggest|oldest|youngest|longest|shortest|maximum|minimum|fewest|greatest|earliest|latest|newest|best|worst)\b', re.I)
SINGQ = re.compile(r'^\s*(which|what|who)\s+(is|was|has|had|one|\w+\s+(is|has|was))\b', re.I)
PLUR = re.compile(r'\b(top|ones|all|each|both|those|these|them|\d+)\b', re.I)
EACHQ = re.compile(r'\b(each|every|per|for each)\b', re.I)


def run(sql, db, n=1001):
    try:
        con = sqlite3.connect(f'file:{REPO}/data/sparc/database/{db}/{db}.sqlite?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
        t0 = time.time(); con.set_progress_handler(lambda: 1 if time.time() - t0 > 5 else 0, 10000)
        cur = con.execute(sql); rows = cur.fetchmany(n); cols = [d[0] for d in cur.description or []]; con.close(); return rows, cols
    except Exception: return None, None


def checks(a):
    sql, q, db = a
    v = set()
    rows, cols = run(sql or '', db)
    if rows is None: return a, v
    try: ast = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: ast = None
    top = ast if isinstance(ast, exp.Select) else (ast.find(exp.Select) if ast is not None else None)
    if COUNTQ.search(q) and not GROUPW.search(q):
        if len(rows) != 1 or len(cols) != 1 or not isinstance(rows[0][0], (int, float)): v.add('K1')
    if isinstance(top, exp.Select) and not top.args.get('group'):
        aggs = [e for e in top.expressions if (e.this if isinstance(e, exp.Alias) else e).find(exp.AggFunc)]
        bare = [e for e in top.expressions if not (e.this if isinstance(e, exp.Alias) else e).find(exp.AggFunc) and (e.this if isinstance(e, exp.Alias) else e).find(exp.Column)]
        if aggs and bare: v.add('K2')
        if aggs and EACHQ.search(q): v.add('K4')
    if SUPQ.search(q) and SINGQ.search(q) and not PLUR.search(q) and len(rows) > 1: v.add('K3')
    if len(rows) == 1 and all(x is None for x in rows[0]): v.add('K5')
    if isinstance(top, exp.Select):
        names = [((e.this if isinstance(e, exp.Alias) else e).sql().lower()) for e in top.expressions]
        if len(names) != len(set(names)): v.add('K6')
    import j5 as V
    f = V.flags((sql, q, db))[1]
    if 'V' in f: v.add('V')
    if 'J' in f: v.add('J')
    return a, v


ALL = ['K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'V', 'J']


def main():
    import em_class as EC
    for sp in ('train', 'dev'):
        S, T = EC.load(sp)
        jobs = sorted({(c['sql'], t['q'], t['db']) for t in T for c in t['cands'] + ([t['route']] if t.get('route') else []) if c and c['sql']} | {(t['gold'], t['q'], t['db']) for t in T})
        with ProcessPoolExecutor(8) as ex: CK = dict(ex.map(checks, jobs, chunksize=16))
        D = defaultdict(list)
        for i, t in enumerate(T): D[t['did']].append(i)
        base = [S.select(t, prune=False)['ok'] for t in T]
        im = lambda o: sum(all(o[i] for i in v) for v in D.values())
        print(f'== {sp}:{len(T)} 轮;不剪枝复刻栈 QM {100*sum(base)/len(T):.2f} 整段 {100*im(base)/len(D):.2f}')
        for k in ALL + ['K1+K2+K3+K5+K6']:
            ks = set(k.split('+'))
            gv = sum(bool(CK[(t['gold'], t['q'], t['db'])] & ks) for t in T)
            n = err = 0
            for t in T:
                for c in t['cands']:
                    if c['sql'] and CK[(c['sql'], t['q'], t['db'])] & ks: n += 1; err += not c['ok']
            new = []
            for t in T:
                t2 = dict(t); cs = [dict(c) for c in t['cands']]
                bad = [i for i, c in enumerate(cs) if c['sql'] and CK[(c['sql'], t['q'], t['db'])] & ks]
                if len(bad) < sum(1 for c in cs if c['sql']):
                    for i in bad: cs[i]['sql'] = ''
                    if t.get('route') and t['route']['sql'] and CK[(t['route']['sql'], t['q'], t['db'])] & ks: t2['route'] = dict(t['route'], sql='')
                t2['cands'] = cs; new.append(S.select(t2, prune=False)['ok'])
            w = sum(b and not a for a, b in zip(base, new)); l = sum(a and not b for a, b in zip(base, new))
            print(f'   {k:<16} gold 违反 {gv}({100*gv/len(T):.1f}%);候选违反 {n},其中 TS 错 {100*err/max(n,1):.1f}%;过滤后 QM {100*sum(new)/len(T):.2f} 整段 {100*im(new)/len(D):.2f}(赢/输 {w}/{l})', flush=True)


if __name__ == '__main__':
    main()
