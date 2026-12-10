#!/usr/bin/env python3
"""未收割空间分类 + 各机制的理论上限与破坏风险(只作测量;test-suite 实例不进入任何选择)。

对"池中有正解却没选中"的轮,按优先序互斥归类:
  R 同簇混杂·代表选错  胜出簇里本来就有正解成员(与错误成员在原库上结果相同,是假同意的另一面),代表规则挑了错的
  C 平票               正解所在簇与胜出簇票数相同,输在打破平局
  B 假同意             胜出(错)簇成员在 test-suite 实例上并不等价;按实例签名拆开后,正解簇票数 > 拆后最大子簇(可翻)
                       或 = 拆后最大子簇(打平)
  A 少数派单例         正解只有 1 票,胜出簇 ≥2 票且拆开后仍占优
  D 少数派多票         正解 ≥2 票但仍少于胜出簇
另记:碎片化(≥3 个不同执行结果)、正解与胜出答案的元组重叠(A/D)、按单路线准确率加权能否翻盘(上限)、
破坏风险(当前选对且 ≥2 簇的轮里,按实例签名拆开后正解子簇会输 / 打平)。
"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (NT, DB, SQL, TS, OLD, OLD8B, P16, ORIG, HERE, pick, rep, run_sql, rsig,
                    ts_instances, jaccard)

TS_CAP = 8
POOLS = {'旧池 6': OLD, '旧池 6·锚 r8b': OLD8B, '全部 16(8→8b)': P16}
ACC = {r: float(TS[r].mean()) for r in TS}            # 仅用于"先验能否翻盘"的上限估计
ORDER = ['R 同簇混杂·代表选错', 'C 平票', 'B 假同意·拆后可翻', 'B 假同意·拆后打平',
         'A 少数派单例', 'D 少数派多票', 'E 全部执行报错']

NEED = defaultdict(set)
for _runs in POOLS.values():
    for _t in range(NT):
        if not any(TS[r][_t] for r in _runs):
            continue
        _k, _best, _g = pick(_runs, _t)
        if not _g or (TS[_runs[_k]][_t] and len(_g) < 2):
            continue
        for _mem in _g.values():
            for _i in _mem:
                NEED[_t].add(_runs[_i])


def work(t):
    inst = ts_instances(DB[t], TS_CAP)
    return t, {r: tuple(rsig(run_sql(p, SQL[r][t])) for p in inst) for r in NEED[t]}


if __name__ == '__main__':
    todo = sorted(NEED)
    print(f'需要实例签名的轮 {len(todo)} / 候选 {sum(len(v) for v in NEED.values())} / 每库实例上限 {TS_CAP}',
          flush=True)
    INST = {}
    with ProcessPoolExecutor(max_workers=16) as ex:
        for n, (t, d) in enumerate(ex.map(work, todo, chunksize=4), 1):
            INST[t] = d
            if n % 150 == 0:
                print(f'  {n}/{len(todo)}', flush=True)

    def isig(r, t):
        return INST[t][r]

    OUT = {}
    for pname, runs in POOLS.items():
        cat, frag, pflip, ctype = Counter(), Counter(), Counter(), Counter()
        ov = defaultdict(list)
        harm = harm_tie = n_multi = oracle = 0
        for t in range(NT):
            if not any(TS[r][t] for r in runs):
                continue
            oracle += 1
            k, best, g = pick(runs, t)
            if not g:
                if not TS[runs[k]][t]:
                    cat['E 全部执行报错'] += 1
                continue
            if TS[runs[k]][t]:
                if len(g) >= 2:
                    n_multi += 1
                    n_true = sum(1 for i in g[best] if TS[runs[i]][t])
                    ro = max(max(Counter(isig(runs[i], t) for i in g[s]).values()) for s in g if s != best)
                    harm += n_true < ro
                    harm_tie += n_true == ro
                continue
            corr = [s for s in g if any(TS[runs[i]][t] for i in g[s])]
            if best in corr:
                c = 'R 同簇混杂·代表选错'
            else:
                n_win = len(g[best])
                n_corr = max(len(g[s]) for s in corr)
                n_corr_true = max(sum(1 for i in g[s] if TS[runs[i]][t]) for s in corr)
                sub = Counter(isig(runs[i], t) for i in g[best])
                largest = max(sub.values())
                if n_corr == n_win:
                    c = 'C 平票'
                    ctype['全是单票' if n_win == 1 else '多票打平'] += 1
                elif len(sub) > 1 and n_corr_true > largest:
                    c = 'B 假同意·拆后可翻'
                elif len(sub) > 1 and n_corr_true == largest:
                    c = 'B 假同意·拆后打平'
                elif n_corr == 1:
                    c = 'A 少数派单例'
                else:
                    c = 'D 少数派多票'
                ws = sum(ACC[runs[i]] for i in g[best])
                wc = max(sum(ACC[runs[i]] for i in g[s]) for s in corr)
                pflip[c] += wc > ws
                if c[0] in 'AD':
                    sc = max(corr, key=lambda s: (len(g[s]), -min(g[s])))
                    rc = run_sql(ORIG(DB[t]), SQL[runs[rep(runs, t, g[sc])]][t])
                    rw = run_sql(ORIG(DB[t]), SQL[runs[k]][t])
                    ov[c].append(jaccard(rc, rw))
            cat[c] += 1
            frag[c] += len(g) >= 3

        miss = sum(cat.values())
        print(f'\n{"="*96}\n【{pname}】池含正解 {oracle} 轮 | 未收割 {miss} 轮 = {100*miss/NT:.2f}pp')
        print(f'  {"类":<20}{"轮":>5}{"pp":>7}{"占未收割":>9}{"≥3个答案":>10}{"先验可翻(上限)":>15}{"元组重叠均值 / ≥0.5":>22}')
        rows = {}
        for c in ORDER:
            n = cat[c]
            if not n:
                continue
            o = ov.get(c)
            ovs = f'{np.mean(o):.2f} / {100*np.mean([x >= .5 for x in o]):.0f}%' if o else '—'
            print(f'  {c:<18}{n:5d}{100*n/NT:7.2f}{100*n/max(miss,1):8.1f}%{100*frag[c]/n:9.1f}%'
                  f'{pflip[c]:15d}{ovs:>22}')
            rows[c] = dict(turns=n, pp=100 * n / NT, share=100 * n / max(miss, 1), frag=100 * frag[c] / n,
                           prior_flip=int(pflip[c]), overlap=float(np.mean(o)) if o else None)
        if ctype:
            print('  C 细分:' + ' / '.join(f'{k} {v}' for k, v in ctype.items()))
        ceil = cat['B 假同意·拆后可翻'] + 0.5 * cat['B 假同意·拆后打平'] - harm - 0.5 * harm_tie
        print(f'  破坏风险(当前选对且 ≥2 簇的 {n_multi} 轮):按实例签名拆开后会输 {harm} 轮、打平 {harm_tie} 轮')
        print(f'  理想探针的净上限 = B可翻 + ½·B打平 − 会输 − ½·打平 = {ceil:+.1f} 轮 = {100*ceil/NT:+.2f}pp')
        print(f'  路线先验的翻盘上限(未计破坏) = {sum(pflip.values())} 轮 = {100*sum(pflip.values())/NT:.2f}pp')
        OUT[pname] = dict(oracle=oracle, miss=miss, cats=rows, c_types=dict(ctype), harm=harm,
                          harm_tie=harm_tie, probe_net_ceiling_pp=100 * ceil / NT)
    json.dump(OUT, open(os.path.join(HERE, 'categorize.json'), 'w'), ensure_ascii=False, indent=1)
    print('\n写出', os.path.join(HERE, 'categorize.json'))
