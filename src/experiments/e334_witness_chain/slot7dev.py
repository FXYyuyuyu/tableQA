#!/usr/bin/env python3
"""e334 步骤 13 dev 版(零 GPU,静态换槽，不重跑同步):同 slot7.py,底池由 RUNS(8 个运行名)给出，DSN=SParC|CoSQL。
用法:DSN=.. RUNS=.. slot7dev.py <候选运行名...>"""
import os, sys, json
sys.path.insert(0, 'src/experiments/e331_divergence_repair')
from diag import S, labels, prep, metr, NP
from concurrent.futures import ProcessPoolExecutor

DSN = os.environ['DSN']; BR = os.environ['RUNS'].split(',')
sel = lambda T: [S.select(t, prune=False, use_route=False) for t in T]
base = S.set_ctx(json.load(open(f'src/experiments/e273_select_train/cache_dev_{"e329cr" if DSN == "CoSQL" else "e329sr"}.json')))


def _p(a): return a, prep(*a)


def chain(run):
    tr = {(str(t['dialog_id']), t['turn_id']): t['pred_sql'] or '' for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
    raws = [(tr[(t['did'], t['tid'])], t['db']) for t in base]
    with ProcessPoolExecutor(NP) as ex: P = dict(ex.map(_p, sorted(set(raws)), chunksize=16))
    out = [dict(raw=r, sql=P[(r, db)][0], r4=P[(r, db)][1]) for r, db in raws]
    L = labels(f'{DSN} dev', {(c['sql'], t['gold'], t['db']) for c, t in zip(out, base)})
    for c, t in zip(out, base): c['ok'] = bool(c['sql']) and L.get((c['sql'], t['gold'], t['db']), False)
    return out


A = S.set_ctx([dict(t, cands=[dict(c, slot=k) for k, c in enumerate(cs)]) for t, cs in zip(base, zip(*[chain(r) for r in BR]))])


K = int(os.environ.get('SLOT', 7))    # 11-02:SLOT=k(≠7)时为替换槽 k(底池槽 7 置空 = 7 链),报告相对 7 链


def put(T0, c7, k=7):
    T = json.loads(json.dumps(T0))
    for i, t in enumerate(T): t['cands'][k] = dict(slot=k, raw='', sql='', r4=False, ok=False) if c7 is None else dict(c7[i], slot=k)
    return S.set_ctx(T)


def cmp(W0, D0, q0, i0, b, D, q, im):
    w = sum(y['ok'] and not x['ok'] for x, y in zip(W0, b)); l = sum(x['ok'] and not y['ok'] for x, y in zip(W0, b))
    dw = sum(all(o for _, o in D[d]) and not all(o for _, o in D0[d]) for d in D0); dl = sum(all(o for _, o in D0[d]) and not all(o for _, o in D[d]) for d in D0)
    return f'{q-q0:+.2f}/{im-i0:+.2f}({w}/{l},{dw}/{dl})'


E = put(A, None); WE = sel(E); qe, ie, DE = metr(E, [w['ok'] for w in WE])
W8 = sel(A); q8, i8, D8 = metr(A, [w['ok'] for w in W8])
sig = lambda c, db: (S.exq(c['sql'], db) or {}).get('sig') if c['sql'] else None
print(f'{DSN} dev 8 链 {q8:.2f}/{i8:.2f};空槽 7 {qe:.2f}/{ie:.2f}(原槽 7 {BR[7]} 相对空槽 {cmp(WE, DE, qe, ie, W8, D8, q8, i8)})', flush=True)
for r in sys.argv[1:]:
    c7 = chain(r); B = put(A if K == 7 else E, c7, K); b = sel(B); q, im, D = metr(B, [x['ok'] for x in b])
    wr = [i for i, c in enumerate(c7) if not c['ok']]
    same = sum(sig(c7[i], A[i]['db']) is not None and sig(c7[i], A[i]['db']) == sig(WE[i], A[i]['db']) for i in wr) / max(1, len(wr))
    rescue = sum(c['ok'] and not w['ok'] for c, w in zip(c7, WE))
    print(f'{r:34s} 单链 {100*sum(c["ok"] for c in c7)/len(A):5.1f} 同错 {100*same:3.0f}% 可救 {rescue:3d} | 对空槽 {cmp(WE, DE, qe, ie, b, D, q, im)} | 对原 8 链 {cmp(W8, D8, q8, i8, b, D, q, im)}', flush=True)
