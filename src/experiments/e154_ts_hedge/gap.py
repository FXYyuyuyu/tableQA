#!/usr/bin/env python3
"""e154:EX 对而 TS 错的轮有多少、能否在同一执行簇内换一个写法救回(dev,零 GPU)。

现役 8 条候选(chan_eval,已 R1/R2),按原库执行规范形分簇,数票选簇 → 写法先验选代表(与部署一致)。
  EX 对 = 选中簇在原库上与 gold 一致(官方口径:列置换不变 / 双空相等 / gold 有 ORDER BY 比行序);
  TS 对 = chan_eval 官方 test-suite 标签。
报:EX 对 TS 错的轮数;其中选中簇里**另有 TS 对的成员**的轮数(= 簇内换代表可救);簇内对错成员的写法差异类型。
"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
import anatomy as A
from transform_probe import canon, run


def feats(sql):
    s = ' ' + re.sub(r'\s+', ' ', (sql or '').lower()) + ' '
    return dict(
        IN子查询=bool(re.search(r'\bin\s*\(\s*select', s)), NOT_IN=' not in ' in s, EXCEPT=' except ' in s,
        JOIN数=s.count(' join '), DISTINCT=' distinct ' in s, GROUP_BY=' group by ' in s,
        COUNT_DISTINCT=bool(re.search(r'count\s*\(\s*distinct', s)), LIMIT=' limit ' in s,
        聚合子查询=bool(re.search(r'=\s*\(\s*select\s+(max|min)', s)), 名称键=bool(re.search(r'\bname\b\s+(not\s+)?in\s*\(', s)))


def diff_kind(bad, good):
    fb, fg = feats(bad), feats(good); out = []
    for k in fb:
        if fb[k] != fg[k]:
            out.append(f'{k}:{fb[k]}→{fg[k]}')
    return ' | '.join(out) or '特征相同'


def main():
    keys, META, SQL, TSL = A.load('dev')
    jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}

    def ex_ok(s, k):
        g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[g]: return False
        return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True

    N = len(keys); stat = Counter(); kinds = Counter(); ex = defaultdict(list)
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            c = CAN.get((SQL[(n, k)], META[k]['db']))
            if c is not None: g[c].append(n)
        if not g: continue
        best = max(g, key=lambda c: (len(g[c]), -min(A.NM.index(n) for n in g[c])))
        mem = g[best]
        rep = max(mem, key=lambda n: (float(A.E.SIGN @ A.E.form(SQL[(n, k)])), -A.NM.index(n)))
        e, t = ex_ok(SQL[(rep, k)], k), TSL[(rep, k)]
        stat['EX对'] += e; stat['TS对'] += t
        if e and not t:
            stat['EX对TS错'] += 1
            good = [n for n in mem if TSL[(n, k)]]
            if good:
                stat['簇内有TS对成员'] += 1
                d = diff_kind(SQL[(rep, k)], SQL[(good[0], k)]); kinds[d] += 1
                if len(ex[d]) < 2: ex[d].append((k, SQL[(rep, k)], SQL[(good[0], k)], META[k]['gold']))
            elif any(TSL[(n, k)] for n in A.NM): stat['簇外有TS对'] += 1
            else: stat['池里无TS对'] += 1
        if t and not e: stat['TS对EX错'] += 1
    print(f'dev {N} 轮;现役规则选出的答案:EX 对 {stat["EX对"]}({100*stat["EX对"]/N:.2f})/ TS 对 {stat["TS对"]}({100*stat["TS对"]/N:.2f})')
    print(f'  EX 对而 TS 错 {stat["EX对TS错"]} 轮({100*stat["EX对TS错"]/N:.2f}pp):'
          f'选中簇里另有 TS 对的成员 {stat["簇内有TS对成员"]}({100*stat["簇内有TS对成员"]/N:.2f}pp)/ 只在别的簇 {stat["簇外有TS对"]} / 池里没有 {stat["池里无TS对"]}')
    print(f'  (反向:TS 对而原库 EX 判错 {stat["TS对EX错"]} 轮)')
    print('\n簇内"被选代表(TS 错)→ TS 对的成员"的写法差异:')
    for d, v in kinds.most_common(12):
        print(f'  {v:>3}  {d}')
        for k, b, gd, gold in ex[d][:1]:
            print(f'       选: {b[:150]}\n       对: {gd[:150]}\n     gold: {gold[:150]}')


if __name__ == '__main__':
    main()
