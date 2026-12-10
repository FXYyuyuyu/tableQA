#!/usr/bin/env python3
"""生成端覆盖(Pass@K) vs 选择端命中(Pass@1)——新池 27B 与旧池 8B 同口径。

定义(逐轮,官方 test-suite 正确性):
  Pass@K  = 从池中任取 K 条路线,其中至少一条正确的期望比例(对全部 C(n,K) 个子集精确求均值)
            —— 生成端的覆盖能力,与如何选择无关。
  Pass@1(随机) = K=1 的值,即随机拿一条路线直接交付。
  Pass@1(选择) = 按部署选择规则(收空签名 + 最大簇 + 列名多数票 + 形式规则)从 n 条中选一条交付。
  选择收割率  = (Pass@1选择 − Pass@1随机) / (Pass@n − Pass@1随机)
            —— 生成端提供的可选空间里,选择端实际拿到了多少。
"""
import json, os, sys, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from diagnose import load, profile  # noqa: 复用同一套加载与选择规则


def passk_curve(TS):
    """对每个 K,精确枚举全部 C(n,K) 子集求 oracle 均值。"""
    NT, n = TS.shape
    out = []
    for K in range(1, n + 1):
        vals = [TS[:, list(c)].any(1).mean() for c in itertools.combinations(range(n), K)]
        out.append(100 * float(np.mean(vals)))
    return out


def report(tag, D, label_names=True):
    NAMES, SIG, COL, FRM, TXT, TS, DLG = D
    n = TS.shape[1]
    curve = passk_curve(TS)
    p = profile(tag, *D)
    p1_rand, pk = curve[0], curve[-1]
    harvest = 100 * (p['qm'] - p1_rand) / (pk - p1_rand) if pk > p1_rand else float('nan')
    print(f'\n===== {tag}(池规模 {n}) =====')
    print('  生成端覆盖 Pass@K:')
    for K, v in enumerate(curve, 1):
        bar = '█' * int(round((v - 60) / 0.6)) if v > 60 else ''
        print(f'    Pass@{K}  {v:6.2f}   {bar}')
    print(f'  选择端 Pass@1(部署规则)   {p["qm"]:6.2f}')
    print(f'  对照 Pass@1(随机取一条)   {p1_rand:6.2f}   ⇒ 选择规则净增 {p["qm"]-p1_rand:+.2f}pp')
    print(f'  生成端可选空间 Pass@{n}−Pass@1 = {pk - p1_rand:.2f}pp')
    print(f'  ★选择收割率 {harvest:.1f}%  (剩余 {pk - p["qm"]:.2f}pp 是"答案在池里却没选中")')
    if label_names:
        print('  逐条路线 Pass@1:')
        for i, nm in enumerate(NAMES):
            print(f'    {nm:<28} {100*TS[:, i].mean():6.2f}')
    return dict(tag=tag, k=n, passk=curve, pass1_select=p['qm'], pass1_random=p1_rand,
                oracle=pk, harvest_pct=harvest, im=p['im'],
                per_route={nm: 100 * float(TS[:, i].mean()) for i, nm in enumerate(NAMES)})


NEW = load(os.path.join(HERE, 'cache27.jsonl'), sig_from_cache=False)
OLD = load('src/experiments/e081_contrastive/cache.jsonl', sig_from_cache=True)

res = [report('新池 6 条推理路线 · Qwen3.8-27B', NEW),
       report('旧池 8 候选 · Qwen3-8B', OLD)]

print('\n' + '=' * 78)
print('【对照小结】')
print(f'  {"":<34}{"新池 27B":>12}{"旧池 8B":>12}')
a, b = res
for k, lab in (('pass1_random', '随机单条 Pass@1'), ('pass1_select', '选择后 Pass@1'),
               ('oracle', '全池覆盖 Pass@K'), ('harvest_pct', '选择收割率 %')):
    print(f'  {lab:<32}{a[k]:12.2f}{b[k]:12.2f}')

json.dump(res, open(os.path.join(HERE, 'passk.json'), 'w'), ensure_ascii=False, indent=1)
print('\n写出', os.path.join(HERE, 'passk.json'))
