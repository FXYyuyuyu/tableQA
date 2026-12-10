#!/usr/bin/env python3
"""e153 候选精进的上限(train 镜像集,零 GPU;gold 只用于打分)。

对每条候选 c:
  独错   = c 错、其余 7 条中 ≥5 条对的轮(候选自身缺陷,最可能靠改提示词修好);
  U1     = 把 c 在独错轮上的答案换成"其余答对者"的答案后,池数票的变化;
  U2     = 把 c 在"池里有人答对"的所有错轮上换成正确答案后,池数票的变化(不引入新信息时改这一条的理论极限);
  部件差 = 独错时 c 的 SQL 与一个答对同伴的 SQL 在 evaluator 部件上的差(投影 / 条件 / 分组排序 / 关键字 / 部件全对=FROM/值)。
选择规则与部署一致(最大簇 → 写法先验 → 位置);判对 = 原库官方口径(规范形)。
"""
import os, sys, random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
import anatomy as A
from transform_probe import canon, run


def main():
    keys, META, SQL, _ = A.load('train')
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}

    def ok_s(s, k):
        g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[g]: return False
        return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
    OK = {(n, k): ok_s(SQL[(n, k)], k) for n in A.NM for k in keys}

    def vote(k, sql_of):
        g = defaultdict(list)
        for n in A.NM:
            c = CAN.get((sql_of(n), META[k]['db']))
            if c is not None: g[c].append(n)
        if not g: return False
        best = max(g, key=lambda c: (len(g[c]), -min(A.NM.index(n) for n in g[c])))
        rep = max(g[best], key=lambda n: (float(A.E.SIGN @ A.E.form(sql_of(n))), -A.NM.index(n)))
        return ok_s(sql_of(rep), k)

    N = len(keys)
    base = {k: vote(k, lambda n, k=k: SQL[(n, k)]) for k in keys}
    print(f'train 镜像 {N} 轮;数票基线 {100*sum(base.values())/N:.2f};pass@8 {100*sum(any(OK[(n,k)] for n in A.NM) for k in keys)/N:.2f}')
    print(f'\n{"候选":<10}{"单链":>7}{"独错":>5}{"U1 数票":>9}{"可修错":>7}{"U2 数票":>9}   独错时与答对同伴的部件差(前 3)')
    rows = {}
    for c in A.NM:
        solo = [k for k in keys if not OK[(c, k)] and sum(OK[(m, k)] for m in A.NM if m != c) >= 5]
        fixable = [k for k in keys if not OK[(c, k)] and any(OK[(m, k)] for m in A.NM)]
        def patched(kset):
            tot = 0
            for k in keys:
                if k in kset:
                    right = next(m for m in A.NM if OK[(m, k)])
                    tot += vote(k, lambda n, k=k, right=right: SQL[(right, k)] if n == c else SQL[(n, k)])
                else: tot += base[k]
            return 100 * (tot - sum(base.values())) / N
        u1, u2 = patched(set(solo)), patched(set(fixable))
        diff = Counter()
        for k in solo:
            peer = next(m for m in A.NM if m != c and OK[(m, k)])
            f = A.part_f1(SQL[(c, k)], SQL[(peer, k)], META[k]['db'])
            diff[A.classify(f) if f is not None else '无法解析'] += 1
        rows[c] = solo
        print(f'{c:<10}{100*sum(OK[(c,k)] for k in keys)/N:>7.2f}{len(solo):>5}{u1:>+9.2f}{len(fixable):>7}{u2:>+9.2f}   '
              + ' / '.join(f'{x} {v}' for x, v in diff.most_common(3)))
    # 样例:独错最多的两条候选各 6 例
    worst = sorted(A.NM, key=lambda c: -len(rows[c]))[:2]
    rnd = random.Random(0)
    for c in worst:
        print(f'\n===== {c} 独错样例 =====')
        for k in rnd.sample(rows[c], min(6, len(rows[c]))):
            peer = next(m for m in A.NM if m != c and OK[(m, k)])
            print(f'  {k} {META[k]["db"]}\n    它: {SQL[(c, k)][:200]}\n    对: {SQL[(peer, k)][:200]}')


if __name__ == '__main__':
    main()
