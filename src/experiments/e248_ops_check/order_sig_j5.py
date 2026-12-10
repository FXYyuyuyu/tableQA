#!/usr/bin/env python3
"""e248 补充(用户"其他思路"):投票签名的行序对齐。官方评测在 gold 含 ORDER BY 时按行序比较,而投票签名一律忽略行序,
导致"同一行集合、不同顺序"的候选被并成一组(dev 例:ORDER BY … DESC vs ASC、缺 ORDER BY)。
J5(train):① 判对改为官方口径(gold 有 ORDER BY 时按序)后,池投票答案中"只错在顺序"的轮数;
② 签名改为:候选有顶层 ORDER BY 时保留行序,否则不变 → 简化多数票 赢/输。用法:order_sig_j5.py train|dev"""
import json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e158_calibration_hints']
from mtsql.common import bootstrap_paths, db_path; bootstrap_paths()
from mtsql.execution import executor
from transform_probe import canon
from h1_rule import rewrite as h1b

SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'train'
POOL = {'train': ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit'],
        'dev': ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']}[SPLIT]
ORD = re.compile(r'\border\s+by\b', re.I)


def top_order(sql):
    """顶层 ORDER BY(去掉括号内子查询后仍有 order by)。"""
    s = sql or ''; depth = 0; out = []
    for ch in s:
        depth += ch == '('; out.append(ch if depth == 0 else ' '); depth -= ch == ')'
    return bool(ORD.search(''.join(out)))


def rows(a):
    import nodistinct as N
    s, db = a
    return N.job((s or '', db))[1]


def sigs(a):
    s, db = a
    r = executor.run(s or '', db_path('sparc', db))
    if r.status != 'ok': return None, None
    if not r.rows: e = ((), tuple(c.lower() for c in r.columns)); return e, e
    return (canon(r.rows), len(r.columns)), (('ord', canon(r.rows, ordered=True)) if top_order(s) else (canon(r.rows), len(r.columns)))


def main():
    T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in POOL]
    keys = sorted(T[0], key=lambda k: (int(k[0]), k[1]))
    G = {k: (T[0][k]['gold'], T[0][k]['db_id']) for k in keys}
    cand = {(c, k): T[c][k]['pred_sql'] or '' for c in range(8) for k in keys}
    with ProcessPoolExecutor(20) as ex:
        S = dict(zip(cand, ex.map(sigs, [(s, G[k][1]) for (c, k), s in cand.items()], chunksize=16)))
        RJ = sorted({(h1b(s, T[0][k]['question'], True) or s, G[k][1]) for (c, k), s in cand.items()} | set(G.values()))
        RW = dict(zip(RJ, ex.map(rows, RJ, chunksize=16)))

    def okf(s, k, ordered):
        s = h1b(s, T[0][k]['question'], True) or s
        p, g = RW[(s, G[k][1])], RW[G[k]]
        if p is None or g is None: return False
        o = ordered and bool(ORD.search(G[k][0]))
        return canon(p, ordered=o) == canon(g, ordered=o)

    def vote(k, which):
        grp = {}
        for c in range(8):
            s = S[(c, k)][which]
            if s is not None: grp.setdefault(s, []).append(c)
        if not grp: return cand[(0, k)]
        w = max(grp, key=lambda x: (len(grp[x]), -min(grp[x])))
        return cand[(min(grp[w]), k)]
    v0 = {k: vote(k, 0) for k in keys}; v1 = {k: vote(k, 1) for k in keys}
    a = [okf(v0[k], k, False) for k in keys]; b = [okf(v0[k], k, True) for k in keys]
    print(f'== {SPLIT}:池投票(现签名)QM 忽略行序 {100*sum(a)/len(keys):.2f} / 官方行序口径 {100*sum(b)/len(keys):.2f};只错在顺序 {sum(x and not y for x, y in zip(a, b))} 轮')
    w = sum(okf(v1[k], k, True) and not okf(v0[k], k, True) for k in keys); l = sum(okf(v0[k], k, True) and not okf(v1[k], k, True) for k in keys)
    ch = sum(v1[k] != v0[k] for k in keys)
    print(f'   行序签名(候选有顶层 ORDER BY 时按序):提交改变 {ch} 轮,赢/输 {w}/{l}(官方行序口径)')


if __name__ == '__main__':
    main()
