#!/usr/bin/env python3
"""M5 簇内代表细化 —— 看到分类结果后追加(**非预注册**;门槛沿用 G1~G4,只记为探索性)。

分类(categorize.py)显示「旧池 6·锚 r8b」未收割的 100 轮里 31 轮是 R:胜出簇里本来就有正解成员,
只是簇内代表规则(列名多数票 → 形式规则 → 位置)挑了错的那个;而 B(胜出簇全错但内部不等价)为 0。
这类不需要改"选哪个簇",只需要换代表。同时,路线先验作为票权几乎翻不动簇间比较(上限 7 轮),
作为簇内代表的依据却正好瞄准 R。

1. R 类诊断:正解成员在簇内的占比、错误代表与正解成员的列名 / 形式分差异、路线分布、
   理想簇内多数(按 test-suite 实例签名,仅测量)与探针簇内多数各能救多少
2. 端到端:只换代表、不改胜出簇(二折交叉验证挑变体)
"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vote_refine as V
from common import (NT, DB, SQL, TS, COL, FRM, OLD, OLD8B, P16, LABEL, HERE, pick, rep, run_sql, rsig,
                    ts_instances)

POOLS = V.POOLS
TS_CAP = 8


def r_turns(runs):
    out = []
    for t in range(NT):
        if not any(TS[r][t] for r in runs):
            continue
        k, best, g = pick(runs, t)
        if g and not TS[runs[k]][t] and any(TS[runs[i]][t] for i in g[best]):
            out.append((t, k, sorted(g[best])))
    return out


def inst_work(args):
    t, routes = args
    inst = ts_instances(DB[t], TS_CAP)
    return t, {r: tuple(rsig(run_sql(p, SQL[r][t])) for p in inst) for r in routes}


def diagnose(pname, runs, INST):
    rows = r_turns(runs)
    if not rows:
        return
    frac, colsame, frmgap, oracle_fix, probe_fix = [], 0, [], 0.0, 0.0
    rep_route, corr_route = Counter(), Counter()
    sf = V.psig_fn(V.PROBE_KINDS)
    for t, k, mem in rows:
        corr = [i for i in mem if TS[runs[i]][t]]
        frac.append(len(corr) / len(mem))
        colsame += all(COL[runs[i]][t] == COL[runs[k]][t] for i in corr)
        frmgap.append(FRM[runs[k]][t] - max(FRM[runs[i]][t] for i in corr))
        rep_route[runs[k]] += 1
        for i in corr:
            corr_route[runs[i]] += 1
        # 理想簇内多数:按 test-suite 实例签名分组(正解成员共享 gold 的实例结果,必在同一组)
        grp = Counter(INST[t][runs[i]] for i in mem)
        csig = INST[t][runs[corr[0]]]
        wmax = max([v for s, v in grp.items() if s != csig] or [0])
        oracle_fix += 1.0 if grp[csig] > wmax else (0.5 if grp[csig] == wmax else 0.0)
        # 探针簇内多数(可部署)
        pg = defaultdict(list)
        for i in mem:
            pg[sf(runs[i], t)].append(i)
        top = max(len(m) for m in pg.values())
        tops = [m for m in pg.values() if len(m) == top]
        probe_fix += np.mean([any(TS[runs[i]][t] for i in m) and not any(not TS[runs[i]][t] for i in m) for m in tops])
    n = len(rows)
    print(f'\n【{pname}】R 类 {n} 轮')
    print(f'  正解成员占胜出簇比例 均值 {np.mean(frac):.2f};正解占簇内多数的轮 {sum(f > .5 for f in frac)} / 恰好一半 {sum(f == .5 for f in frac)}')
    print(f'  错误代表与正解成员列名完全相同 {colsame}/{n}(相同 ⇒ 是形式规则 / 位置挑错;不同 ⇒ 列名多数票挑错)')
    print(f'  形式分:错误代表 − 正解成员最高 均值 {np.mean(frmgap):+.2f}(>0 说明形式规则主动偏向了错的写法)')
    print(f'  被选错误代表的路线:' + ' / '.join(f'{LABEL[r]} {c}' for r, c in rep_route.most_common(6)))
    print(f'  正解成员的路线:    ' + ' / '.join(f'{LABEL[r]} {c}' for r, c in corr_route.most_common(6)))
    print(f'  理想簇内多数(test-suite 实例,仅测量)可救 {oracle_fix:.1f} 轮 | 探针簇内多数(可部署,纯正解子簇才算救)可救 {probe_fix:.1f} 轮')


def m_rep_probe(kinds, prior_tie=False):
    sf = V.psig_fn(kinds)

    def mk(runs):
        def f(t):
            k, best, g = pick(runs, t)
            if not g or len(g[best]) < 2:
                return k
            sub = defaultdict(list)
            for i in g[best]:
                sub[sf(runs[i], t)].append(i)
            if len(sub) == 1:
                return k
            if prior_tie:
                w = V.W['acc'][V.FOLD[t]]
                big = max(sub.values(), key=lambda m: (len(m), max(w[runs[i]] for i in m), -min(m)))
            else:
                big = max(sub.values(), key=lambda m: (len(m), -min(m)))
            return rep(runs, t, big)
        return f
    return mk


def m_rep_prior(colmaj_first):
    def mk(runs):
        def f(t):
            k, best, g = pick(runs, t)
            if not g or len(g[best]) < 2:
                return k
            w = V.W['acc'][V.FOLD[t]]
            lv = mem = sorted(g[best])
            if colmaj_first:
                lv2 = [i for i in mem if COL[runs[i]][t] is not None]
                if len(lv2) >= 2:
                    cc = Counter(COL[runs[i]][t] for i in lv2)
                    top = max(cc.items(), key=lambda kv: kv[1])[0]
                    lv = [i for i in lv2 if COL[runs[i]][t] == top] or mem
            return max(lv, key=lambda i: (w[runs[i]], FRM[runs[i]][t], -i))
        return f
    return mk


if __name__ == '__main__':
    print('计算探针签名 …', flush=True)
    with ProcessPoolExecutor(max_workers=12) as ex:
        for t, d in ex.map(V.probe_work, range(NT), chunksize=8):
            V.PSIG[t] = d
    need = defaultdict(set)
    for runs in POOLS.values():
        for t, k, mem in r_turns(runs):
            need[t] |= {runs[i] for i in mem}
    INST = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for t, d in ex.map(inst_work, [(t, sorted(v)) for t, v in need.items()], chunksize=2):
            INST[t] = d
    for p, runs in POOLS.items():
        diagnose(p, runs, INST)

    V.run_family('M5 簇内代表细化(分类后追加·探索性)', {
        '不改(数票)': V.m_base,
        '代表=探针簇内多数·四种': m_rep_probe(V.PROBE_KINDS),
        '代表=探针簇内多数·切片': m_rep_probe(('half0', 'half1')),
        '代表=探针簇内多数·行复制': m_rep_probe(('dup',)),
        '代表=探针簇内多数·四种,平局比先验': m_rep_probe(V.PROBE_KINDS, prior_tie=True),
        '代表=路线先验(列名多数票之后)': m_rep_prior(True),
        '代表=路线先验(直接)': m_rep_prior(False)})
    json.dump(V.REPORT, open(os.path.join(HERE, 'rep_refine.json'), 'w'), ensure_ascii=False, indent=1, default=str)
    print('写出', os.path.join(HERE, 'rep_refine.json'))
