#!/usr/bin/env python3
"""e333 步骤 1(零 GPU):用户 10-31 问"池里有 TS 正解但投错"的错轮有没有把握收割。
四缓存复刻栈(e331 diag.load),对每个"有正解错轮"统计：正解所在簇票数 / 胜簇票数 / 票差;
是否同簇(簇对、代表错);是否 IM 可收(只错一轮段的首错轮);以及"在得票相近的簇间改选"的盈亏线(当前选对:选错比)。"""
import os, sys
from collections import Counter, defaultdict
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e331_divergence_repair')
from diag import S, load, metr


def clusters(t):
    g = defaultdict(list)
    for c in t['cands']:
        e = S.exq(c['sql'], t['db'])
        if e is not None: g[e['sig']].append(c)
    return g


if __name__ == '__main__':
    for nm in sys.argv[1:] or ['CoSQL train', 'CoSQL dev', 'SParC train', 'SParC dev']:
        T = load(nm); B = [S.select(t, prune=False, use_route=False) for t in T]; ok = [b['ok'] for b in B]
        q, im, D = metr(T, ok)
        single = {d for d, v in D.items() if sum(not o for _, o in v) == 1}
        Cnt = Counter(); mg = Counter(); harvest = Counter(); near = Counter()
        for t, b, o in zip(T, B, ok):
            g = clusters(t); e = S.exq(b['sql'], t['db']); ws = e['sig'] if e else None
            wv = len(g.get(ws, [])) if ws is not None else 0
            # 近平票轮(胜簇与次簇差 ≤1)上当前的对错：给"改选次簇"的盈亏线
            vs = sorted((len(v) for v in g.values()), reverse=True)
            if len(vs) >= 2 and vs[0] - vs[1] <= 1:
                sec = [s for s in g if s != ws and len(g[s]) == max(len(g[x]) for x in g if x != ws)]
                near['对' if o else ('次簇对' if any(c['ok'] for s in sec for c in g[s]) else '都错')] += 1
            if o or not any(c['ok'] for c in t['cands']): continue
            if any(c['ok'] for c in g.get(ws, [])): Cnt['同簇代表错'] += 1; continue
            rv = max(len(v) for s, v in g.items() if any(c['ok'] for c in v))
            Cnt['异簇'] += 1; mg[min(wv - rv, 4)] += 1
            if t['did'] in single: harvest['异簇'] += 1; harvest[f'票差{min(wv - rv, 4)}'] += 1
        n = Cnt['同簇代表错'] + Cnt['异簇']; nd = len(D)
        print(f'===== {nm}:复刻栈 {q:.2f}/{im:.2f};有正解错轮 {n}:同簇代表错 {Cnt["同簇代表错"]} / 异簇 {Cnt["异簇"]}')
        print('  异簇 胜簇−正解簇 票差分布 ' + ' '.join(f'{k if k < 4 else "≥4"}:{mg[k]}' for k in sorted(mg)))
        print(f'  其中 IM 可收(只错一轮段)异簇 {harvest["异簇"]} 轮 = IM 上限 +{100*harvest["异簇"]/nd:.2f};按票差 ' + ' '.join(f'{k}:{v}' for k, v in sorted(harvest.items()) if k != '异簇'))
        print(f'  近平票轮(差≤1){sum(near.values())}:当前对 {near["对"]} / 次簇对 {near["次簇对"]} / 都错 {near["都错"]} ⇒ 改选盈亏线精度 {100*near["对"]/max(1, near["对"] + near["次簇对"]):.1f}%', flush=True)
