#!/usr/bin/env python3
"""e247 第 6 点:H1c(H1b + 排序短语里的计数词不算"要计数")在池答案上的改对 / 改坏(train 设计;dev 只在定下后跑一次)。
池答案 = 原 8 链简化多数票;对照 H1b(部署现用)。另报 8 条单链上的同一统计(更多样本,看方向是否稳定)。
C1n:SELECT 中只用于排序的非聚合列,若该列在问句中的提及都落在排序短语里 → 删(非聚合版)。
用法:h1c_pool.py train|dev"""
import json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e247_consensus_core', 'src/experiments/e158_calibration_hints']
import shape_scan as S
import h1c_j5 as H
from h1_rule import rewrite as h1b
import sqlglot
from sqlglot import exp

SPLIT = sys.argv[1]
S.SPLIT = SPLIT
POOL = S.POOL if SPLIT == 'train' else ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7',
                                        'e142_chainrw_bankv2', 'e224d_compedit_fix']


def h1c(sql, q): return h1b(sql, H.strip_sort(q), True)


def c1n(sql, q):
    """非聚合排序键:列在问句中出现,但去掉排序短语后不再出现 → 删。"""
    s = S.sel(sql)
    if s is None or not s.args.get('order') or len(s.expressions) < 2: return None
    ocols = {o.this.name.lower() for o in s.args['order'].expressions if isinstance(o.this, exp.Column)}
    q2 = H.SORTP2.sub(' ', q)
    keep = []
    for e in s.expressions:
        b = S.bare(e)
        if b is not None and b.name.lower() in ocols and S.mentioned(b.name, q) and not S.mentioned(b.name, q2): continue
        keep.append(e)
    if len(keep) == len(s.expressions) or not keep: return None
    s.set('expressions', keep); return s.sql(dialect='sqlite')


H.SORTP2 = re.compile(r'\b(sort|sorted|sorting|order|ordered|ordering|rank|ranked|ranking|arrange|arranged)\b[^.?;,]*?\b(by|of|on|according to)\b[^.?;,]*', re.I)


def main():
    O = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in POOL]
    keys = sorted(O[0], key=lambda k: (int(k[0]), k[1]))
    Q = {k: O[0][k]['question'] for k in keys}; G = {k: (O[0][k]['gold'], O[0][k]['db_id']) for k in keys}
    V = {}
    for k in keys:
        db = G[k][1]; sq = [t[k]['pred_sql'] or '' for t in O]; grp = {}
        for i, s in enumerate(sq):
            g = S.SR.sig(s, db, 'sparc')
            if g is not None: grp.setdefault(g, []).append(i)
        V[k] = sq[min(grp[max(grp, key=lambda x: (len(grp[x]), -min(grp[x])))])] if grp else sq[0]
    srcs = {'池': V, **{f'链{c}': {k: O[c][k]['pred_sql'] or '' for k in keys} for c in range(8)}}
    pairs = {}
    for nm, X in srcs.items():
        for k in keys:
            b = h1b(X[k], Q[k], True) or X[k]
            c = h1c(X[k], Q[k]) or X[k]
            n = c1n(c, Q[k]) or c
            pairs[nm, k] = (b, c, n)
    if SPLIT == 'dev':
        sys.path.insert(0, 'src/experiments/e163_first_error'); from first_error import ts
        judge = lambda a: ts(a)
        jobs = sorted({(s, *G[k]) for (nm, k), v in pairs.items() for s in v if len(set(v)) > 1})
        with ProcessPoolExecutor(16) as ex: R = dict(zip(jobs, ex.map(ts, jobs, chunksize=8)))
        ok = lambda s, k: R[(s, *G[k])]
    else:
        jobs = sorted({(s, G[k][1]) for (nm, k), v in pairs.items() for s in v if len(set(v)) > 1} | {G[k] for k in keys})
        with ProcessPoolExecutor(20) as ex: R = dict(zip(jobs, ex.map(S.rows, jobs, chunksize=16)))
        ok = lambda s, k: (p := R[(s, G[k][1])]) is not None and (g := R[G[k]]) is not None and S.canon(p) == S.canon(g)
    print(f'== {SPLIT}:相对 H1b 的增量改写')
    tot = [0, 0, 0, 0]
    for nm in srcs:
        f1 = b1 = f2 = b2 = n1 = n2 = 0
        for k in keys:
            b, c, n = pairs[nm, k]
            if c != b: n1 += 1; f1 += ok(c, k) and not ok(b, k); b1 += ok(b, k) and not ok(c, k)
            if n != c: n2 += 1; f2 += ok(n, k) and not ok(c, k); b2 += ok(c, k) and not ok(n, k)
        if nm != '池': tot = [tot[0] + f1, tot[1] + b1, tot[2] + f2, tot[3] + b2]
        print(f'  {nm:<4} C1(H1c) 触发 {n1:>3} 修好 {f1:>3} 改坏 {b1:>3}   |  C1n 触发 {n2:>3} 修好 {f2:>3} 改坏 {b2:>3}')
    print(f'  8 链合计 C1 修好/改坏 {tot[0]}/{tot[1]}   C1n {tot[2]}/{tot[3]}')
    if SPLIT == 'train':
        for k in keys:
            b, c, n = pairs['池', k]
            if c != b: print('   C1', k, ok(b, k), '→', ok(c, k), '|', Q[k], '\n      ', b, '\n   →  ', c)
            if n != c: print('   C1n', k, ok(c, k), '→', ok(n, k), '|', Q[k], '\n      ', c, '\n   →  ', n)


if __name__ == '__main__':
    main()
