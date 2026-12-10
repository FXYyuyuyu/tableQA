#!/usr/bin/env python3
"""e331 步骤 4:有依据的局部编辑实测(用户第 3 点)。编辑 = 删掉 WHERE 中字面值全部无依据(当前问句 + 此前问句里找不到)的合取项;
依据记录 = 被删的字面值。原位替换(修复版仍是同一条链的一票，不新增候选)。先在两个 train 缓存上设计 / 判定，过了才看 dev。
报：改动候选数、候选级 改对 / 改错、选择层 QM / IM 与 轮 / 段 赢输。"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path.insert(0, 'src/experiments/e331_divergence_repair')
from diag import S, labels, metr, load, NP
from edits import conj, sql_of
import ground_core as G
import sqlglot
from sqlglot import exp


def drop_u(a):
    sql, ctx = a
    try: root = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return a, None
    sel = root if isinstance(root, exp.Select) else root.find(exp.Select)
    if sel is None or not sel.args.get('where'): return a, None
    cs = conj(sel.args['where'].this); keep, gone = [], []
    for c in cs:
        L = G.lits(c.sql(dialect='sqlite'))
        (gone if L and not any(G.grounded(v, ctx) for v in L) else keep).append(c)
    if not gone: return a, None
    sel.set('where', exp.Where(this=exp.and_(*[c.copy() for c in keep])) if keep else None)
    return a, sql_of(root)


if __name__ == '__main__':
    for nm in sys.argv[1:] or ['CoSQL train', 'SParC train']:
        T = load(nm); B = [S.select(t, prune=False, use_route=False) for t in T]; ok = [b['ok'] for b in B]
        q0, im0, D0 = metr(T, ok)
        with ProcessPoolExecutor(NP) as ex: NU = dict(ex.map(drop_u, sorted({(c['sql'], t['ctx']) for t in T for c in t['cands'] if c['sql']}), chunksize=16))
        T2 = json.loads(json.dumps(T)); n = 0
        for t in T2:
            for c in t['cands']:
                s = NU.get((c['sql'], t['ctx'])) if c['sql'] else None
                if s: c['sql0'], c['sql'] = c['sql'], s; n += 1
        L = labels(nm, {(c['sql'], t['gold'], t['db']) for t in T2 for c in t['cands'] if 'sql0' in c})
        fx = br = 0
        for t, t0 in zip(T2, T):
            for c, c0 in zip(t['cands'], t0['cands']):
                if 'sql0' in c:
                    c['ok'] = L.get((c['sql'], t['gold'], t['db']), False); fx += c['ok'] and not c0['ok']; br += c0['ok'] and not c['ok']
        T2 = S.set_ctx(T2); ok2 = [S.select(t, prune=False, use_route=False)['ok'] for t in T2]
        q, im, D = metr(T2, ok2)
        w = sum(a and not b for a, b in zip(ok2, ok)); l = sum(b and not a for a, b in zip(ok2, ok))
        dw = sum(all(o for _, o in D[d]) and not all(o for _, o in D0[d]) for d in D0); dl = sum(all(o for _, o in D0[d]) and not all(o for _, o in D[d]) for d in D0)
        print(f'{nm}:改动候选 {n}(占 {100*n/sum(len(t["cands"]) for t in T):.1f}%),候选级 改对 {fx} / 改错 {br};选择层 {q0:.2f}/{im0:.2f} → {q:.2f}/{im:.2f}(Δ {q-q0:+.2f}/{im-im0:+.2f})轮 {w}/{l} 段 {dw}/{dl}', flush=True)
