#!/usr/bin/env python3
"""e160-C:答案形状加到哪几条链上最好(train 镜像,零 GPU)。

可加形状的 5 条结构化链:e055首轮池 / e057首轮池 / e005 / e007 / 编辑词表(其余 3 条用各自范式的提示,不受该开关影响)。
对 2^5 种"哪些链换成形状版"的组合,算池数票(最大簇 → 写法先验 → 位置)、对基准池的改对 / 改错、pass@8、
两两同结果率(同质化指标)。只在 train 上选组合;选定后 dev 一次检验。
"""
import itertools, json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = ['src/experiments/e149_oracle_anatomy', 'src/experiments/e147_train_mirror']
import anatomy as A
from transform_probe import canon, run
from repair_mirror import rep

SHAPE = {'e055首轮池': 'e160_shape_e055fp', 'e057首轮池': 'e160_shape', 'e005': 'e160_shape_e005',
         'e007': 'e160_shape_e007', '编辑词表': 'e160_shape_compedit'}


def main():
    keys, META, SQL, _ = A.load('train')
    S = dict(SQL); avail = []
    for n, run_name in SHAPE.items():
        p = f'src/runs/{run_name}/traces.jsonl'
        if not os.path.exists(p): continue
        d = {}
        for l in open(p, encoding='utf-8'):
            t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
        if len(d) < len(keys): print(f'{run_name} 未完成({len(d)}/{len(keys)}),跳过'); continue
        with ProcessPoolExecutor(max_workers=16) as ex:
            res = dict(ex.map(rep, [(k, (d[k]['pred_sql'] or '').strip(), META[k]['db']) for k in keys], chunksize=32))
        for k in keys: S[(n + '·形状', k)] = res[k]
        avail.append(n)
    names = list(A.NM) + [n + '·形状' for n in avail]
    jobs = sorted({(S[(n, k)], META[k]['db']) for n in names for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}

    def ok(s, k):
        g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[g]: return False
        return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
    OK = {(n, k): ok(S[(n, k)], k) for n in names for k in keys}
    sig = lambda n, k: CAN.get((S[(n, k)], META[k]['db']))

    def vote(pool, k):
        g = defaultdict(list)
        for n in pool:
            c = sig(n, k)
            if c is not None: g[c].append(n)
        if not g: return False
        best = max(g, key=lambda c: (len(g[c]), -min(pool.index(n) for n in g[c])))
        r = max(g[best], key=lambda n: (float(A.E.SIGN @ A.E.form(S[(n, k)])), -pool.index(n)))
        return OK[(r, k)]

    N = len(keys)
    print(f'train 镜像 {N} 轮;可用形状版 {avail}')
    print('单链:' + ' / '.join(f'{n} {100*sum(OK[(n,k)] for k in keys)/N:.2f}→{100*sum(OK[(n+"·形状",k)] for k in keys)/N:.2f}' for n in avail))
    base = list(A.NM); bv = {k: vote(base, k) for k in keys}
    rows = []
    for r in range(len(avail) + 1):
        for sub in itertools.combinations(avail, r):
            pool = [n + '·形状' if n in sub else n for n in base]
            v = {k: vote(pool, k) for k in keys}
            win = sum(v[k] and not bv[k] for k in keys); loss = sum(bv[k] and not v[k] for k in keys)
            same = sum(sig(a, k) is not None and sig(a, k) == sig(b, k) for k in keys for a, b in itertools.combinations(pool, 2))
            same /= N * len(pool) * (len(pool) - 1) / 2
            orc = sum(any(OK[(n, k)] for n in pool) for k in keys)
            rows.append((sum(v.values()), sub, win, loss, orc, same))
    rows.sort(key=lambda x: -x[0])
    print(f'\n{"换成形状版的链":<44}{"数票":>7}{"Δ":>7}{"改对/改错":>10}{"pass@8":>8}{"两两同结果":>10}')
    b = sum(bv.values())
    for tot, sub, w, l, orc, same in rows:
        print(f'{("、".join(sub) or "(基准)"):<44}{100*tot/N:>7.2f}{100*(tot-b)/N:>+7.2f}{f"{w}/{l}":>10}{100*orc/N:>8.2f}{100*same:>9.1f}%')


if __name__ == '__main__':
    main()
