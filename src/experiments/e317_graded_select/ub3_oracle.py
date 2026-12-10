#!/usr/bin/env python3
"""e317 UB3-oracle(测量工具,不是候选策略):池内无解轮上,"任意子句组合"能否拼出正解。
在每个 FROM 组内,对各子句取成员中出现过的全部取值做笛卡尔积(上限 256 个组合),执行并判对;只要有一个对就记可救。
它是所有"从已有子句拼新 SQL"方法的上界(多数拼接只是其中一点)。"""
import copy, itertools, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e317_graded_select')
import lib as L
import syn as Y


def _run(sql, db):
    """带 5 秒超时的执行(拼出的组合可能是无条件的大连接;项目 executor 无超时)。→ 签名(同 sel.exq)或 None。"""
    import sqlite3, time
    try:
        con = sqlite3.connect(f'file:{L.S.DBP(db)}?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
        t0 = time.time(); con.set_progress_handler(lambda: 1 if time.time() - t0 > 5 else 0, 10000)
        cur = con.execute(sql); cols = [d[0] for d in cur.description] if cur.description else []
        rows = [tuple('' if v is None else str(v) for v in r) for r in cur.fetchmany(20000)]; con.close()
    except Exception: return None
    return (tuple(sorted(rows)), len(cols)) if rows else ((), tuple(c.lower() for c in cols))


def combos(t, cap=64):
    P = Y.parsed(t); fg = defaultdict(list)
    for j, a, k in P: fg[k['from']].append((j, a, k))
    out = set(); pool = {(L.res(c['sql'], t['db']) or {}).get('sig') for c in t['cands']}
    for fk, M in fg.items():
        if fk[0] == 'SETOP' or len(M) < 2: continue
        opts = {}
        for cl in Y.CLAUSES:
            d = {}
            for j, a, k in M: d.setdefault(k[cl], a.args.get(Y.ARG[cl]))
            opts[cl] = list(d.values())
        for n, combo in enumerate(itertools.product(*[opts[cl] for cl in Y.CLAUSES])):
            if n >= cap: break
            e = copy.deepcopy(M[0][1])
            for cl, v in zip(Y.CLAUSES, combo): e.set(Y.ARG[cl], copy.deepcopy(v) if v is not None else None)
            try: s = e.sql(dialect='sqlite')
            except Exception: continue
            r = _run(s, t['db'])
            if r is not None and r not in pool: out.add(s)
    return sorted(out)


def main(name):
    T = L.load(name); sp = L.POOLS[name][0]
    idx = [i for i, t in enumerate(T) if not any(c['ok'] for c in t['cands'])]
    C = {i: combos(T[i]) for i in idx}
    jobs = sorted({(s, T[i]['gold'], T[i]['db']) for i in idx for s in C[i]})
    # 原库判对(删 DISTINCT + 列序无关规范形,sel.jtrain)= 测试库判对的上界;官方 result_eq 在多列同值集时置换枚举会爆炸(e149),上界用不着它
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(20) as ex: OK = dict(zip(jobs, ex.map(L.S.jtrain, jobs, chunksize=8)))
    hit = [i for i in idx if any(OK[(s, T[i]['gold'], T[i]['db'])] for s in C[i])]
    nn = np.array([len(C[i]) for i in idx])
    print(f'== {name}:池内无解 {len(idx)} 轮;有新组合的轮 {(nn > 0).sum()},新组合共 {nn.sum()}(中位 {np.median(nn[nn > 0]) if (nn > 0).any() else 0});'
          f'任意组合拼出原库正解(测试库口径的上界) {len(hit)} 轮(= {100 * len(hit) / len(T):.2f}pp);新组合精度 {sum(OK.values())}/{len(OK)}')
    for i in hit[:8]:
        t = T[i]; s = next(s for s in C[i] if OK[(s, t['gold'], t['db'])])
        print('   例:', t['did'], t['tid'], '|', t['q'][:60], '| gold', t['gold'][:90], '| 拼', s[:120])


if __name__ == '__main__':
    for nm in sys.argv[1:] or ['train']: main(nm)
