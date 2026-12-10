#!/usr/bin/env python3
"""e160 train 镜像评估:三个 e057 变体(答案形状 / 问句取值 / 两者)的单链与入池效果。零 GPU(生成已完成)。

新运行先补与其余链相同的修复(R1 仅外键 + R2,见 e147_train_mirror/repair_mirror.py)。
判对 = 原库官方口径(规范形)。池选择 = 最大执行簇 → 写法先验 → 位置(与 e149/e153 一致的简化规则)。
报:单链(首轮 / 追问 / 全部);池 = 替换 e057 槽 / 作第 9 条加入;对基准池的改对 / 改错;pass@k。
"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = ['src/experiments/e149_oracle_anatomy', 'src/experiments/e147_train_mirror']
import anatomy as A
from transform_probe import canon, run
from repair_mirror import rep

VARS = ['e160_shape', 'e160_vh', 'e160_both', 'e161_split']


def main():
    keys, META, SQL, _ = A.load('train')
    NEW = {}
    for v in VARS:
        p = f'src/runs/{v}/traces.jsonl'
        if not os.path.exists(p): continue
        d = {}
        for l in open(p, encoding='utf-8'):
            t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
        if len(d) < len(keys): print(f'{v}: 只有 {len(d)}/{len(keys)} 轮,跳过'); continue
        with ProcessPoolExecutor(max_workers=16) as ex:
            res = dict(ex.map(rep, [(k, (d[k]['pred_sql'] or '').strip(), META[k]['db']) for k in keys], chunksize=32))
        NEW[v] = res
    names = list(A.NM) + list(NEW)
    S = dict(SQL)
    for v, res in NEW.items():
        for k in keys: S[(v, k)] = res[k]
    jobs = sorted({(S[(n, k)], META[k]['db']) for n in names for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}

    def ok(s, k):
        g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[g]: return False
        return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
    OK = {(n, k): ok(S[(n, k)], k) for n in names for k in keys}

    def vote(pool, k):
        g = defaultdict(list)
        for n in pool:
            c = CAN.get((S[(n, k)], META[k]['db']))
            if c is not None: g[c].append(n)
        if not g: return False
        best = max(g, key=lambda c: (len(g[c]), -min(pool.index(n) for n in g[c])))
        r = max(g[best], key=lambda n: (float(A.E.SIGN @ A.E.form(S[(n, k)])), -pool.index(n)))
        return OK[(r, k)]
    N = len(keys); first = [k for k in keys if k[1] == 0]; fu = [k for k in keys if k[1] > 0]
    acc = lambda n, ks: 100 * sum(OK[(n, k)] for k in ks) / len(ks)
    print(f'train 镜像 {N} 轮(首轮 {len(first)} / 追问 {len(fu)})')
    print(f'{"链":<14}{"全部":>7}{"首轮":>7}{"追问":>7}')
    for n in ['e057首轮池'] + list(NEW): print(f'{n:<14}{acc(n, keys):>7.2f}{acc(n, first):>7.2f}{acc(n, fu):>7.2f}')
    base_pool = list(A.NM)
    bv = {k: vote(base_pool, k) for k in keys}
    orc = lambda pool: 100 * sum(any(OK[(n, k)] for n in pool) for k in keys) / N
    print(f'\n基准池(8 条):数票 {100*sum(bv.values())/N:.2f} / pass@8 {orc(base_pool):.2f}')
    for v in NEW:
        for lab, pool in (('替换 e057', [v if n == 'e057首轮池' else n for n in base_pool]), ('第 9 条', base_pool + [v])):
            nv = {k: vote(pool, k) for k in keys}
            win = sum(nv[k] and not bv[k] for k in keys); loss = sum(bv[k] and not nv[k] for k in keys)
            print(f'  {v:<12}{lab:<8} 数票 {100*sum(nv.values())/N:.2f}({100*(sum(nv.values())-sum(bv.values()))/N:+.2f})'
                  f'  改对/改错 {win}/{loss}  pass@k {orc(pool):.2f}')


if __name__ == '__main__':
    main()
