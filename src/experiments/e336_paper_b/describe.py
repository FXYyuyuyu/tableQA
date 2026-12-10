#!/usr/bin/env python3
"""e336 论文 B 路线描述性数字(零 GPU,选择核心 = sel.select 不剪枝、无路由,不含写法规范化;dev 官方 TS 判对)。
池:部署 7 链(e335ng_s / e335ng_c 缓存去掉槽 7)与 SC@8(e316sci / e316csci)。
报:单链 QM / IM、池 QM / IM、pass@k(全部 / 首轮 / 追问)、两两执行结果一致率、留一、六行变体换成槽 0 副本(纯加权)、去数据库修复。"""
import copy, itertools, sys
import numpy as np
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e317_graded_select')
import lib as L
S = L.S
POOLS = {'SParC 7 链': ('e335ng_s', [7]), 'CoSQL 7 链': ('e335ng_c', [7]), 'SParC SC@8': ('e316sci', []), 'CoSQL SC@8': ('e316csci', [])}
NM = ['P1 结构化·词面', 'P2 先规划', 'P3 最小编辑', 'P4 结构化·语义', 'P5 结构化·非思考', 'P6 先定操作', 'P7 自足改写']


def drop(T, slots):
    T2 = copy.deepcopy(T)
    for t in T2: t['cands'] = [c for c in t['cands'] if c['slot'] not in slots]
    return T2


def pick(T): return np.array([bool(L.base_pick(t)['ok']) for t in T])


def raw(T):
    jobs = sorted({(c['raw'], t['gold'], t['db']) for t in T for c in t['cands'] if c['raw'] and c['raw'] != c['sql']})
    OK = L.judge_jobs('dev', jobs); R = copy.deepcopy(T)
    for t in R:
        for c in t['cands']:
            if c['raw'] != c['sql']: c['sql'] = c['raw']; c['r4'] = False; c['ok'] = bool(c['raw']) and OK[(c['raw'], t['gold'], t['db'])]
    return R


for name, (tag, dr) in POOLS.items():
    T = drop(S.prepare('dev', L.EMPTY, tag=tag), dr); K = len(T[0]['cands'])
    ok = np.array([[c['ok'] for c in t['cands']] for t in T]); tid = np.array([t['tid'] for t in T]); D = L.dlgs(T)
    im1 = [100 * np.mean([ok[v, k].all() for v in D]) for k in range(K)]
    q = pick(T); m = L.metr(T, q)
    sig = [[(L.res(c['sql'], t['db']) or {}).get('sig') for c in t['cands']] for t in T]
    agr = np.mean([np.mean([s[i] is not None and s[i] == s[j] for s in sig]) for i, j in itertools.combinations(range(K), 2)])
    print(f'== {name}(K={K})池 {L.fmt(m)} | 单链 QM 均值 {100 * ok.mean():.2f} 最强 {100 * ok.mean(0).max():.2f} | 单链 IM 均值 {np.mean(im1):.2f} 最强 {max(im1):.2f}')
    print(f'   pass@{K} 全部 {100 * ok.any(1).mean():.2f} 首轮 {100 * ok[tid == 0].any(1).mean():.2f} 追问 {100 * ok[tid > 0].any(1).mean():.2f} | 两两执行结果一致 {100 * agr:.1f}%')
    if 'SC' in name: continue
    print('   单链 QM / IM:' + '; '.join(f'{NM[k]} {100 * ok[:, k].mean():.2f}/{im1[k]:.2f}' for k in range(K)))
    loo = []
    for k in range(K):
        mk = L.metr(T, pick(drop(T, [T[0]['cands'][k]['slot']]))); loo.append(f'{NM[k]} {mk["QM"] - m["QM"]:+.2f}/{mk["IM"] - m["IM"]:+.2f}')
    print('   留一(去掉该链)ΔQM/ΔIM:' + '; '.join(loo))
    T2 = copy.deepcopy(T)
    for t in T2:
        src = next(c for c in t['cands'] if c['slot'] == 0)
        t['cands'] = [dict(src, slot=c['slot']) if c['slot'] in (3, 4) else c for c in t['cands']]
    mc = L.metr(T, pick(T2)); w = L.wl(T, q, pick(T2))
    print(f'   P4/P5 换成 P1 副本(纯加权):{L.fmt(mc)} ΔQM {mc["QM"] - m["QM"]:+.2f} ΔIM {mc["IM"] - m["IM"]:+.2f} 轮 {w[0]}/{w[1]}')
    R = raw(T); qr = pick(R); mr = L.metr(T, qr); w = L.wl(T, qr, q)
    print(f'   去数据库修复:{L.fmt(mr)};修复 ΔQM {m["QM"] - mr["QM"]:+.2f} ΔIM {m["IM"] - mr["IM"]:+.2f} 轮 {w[0]}/{w[1]} 整段 {w[2]}/{w[3]}', flush=True)
