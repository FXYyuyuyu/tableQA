#!/usr/bin/env python3
"""e184-B:原 8 链(e170 池)保持不变,只在某链门控关闭的轮,把它独立模式的输出作为额外候选加入投票(简化数票)。
额外候选只取"该链在本对话中首次关门"之前未偏离的轮(此时其历史与原链相同,输出 = 原历史 + 独立模式,无近似);
另报"所有关门轮"(含偏离后的轮,近似)。train 设计,dev 只看。"""
import json, os, sys
import numpy as np
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror']
import anatomy as A
import flip_band as F
from diag import ORIG

for split in ('train', 'dev'):
    o = ORIG[split]; tag = 'e184' if split == 'train' else 'e184d'
    if split == 'train':
        F.VARIANTS = {f'G·{n}': (f'{tag}_g2_{o[n]}', n, None) for n in A.NM}
        F.VARIANTS['O·e170槽'] = ('e170_shapefirst_vhfollow', 'e057首轮池', None)
        keys, OK, SIG, FORM = F.load_train()
    else:
        F.VARIANTS = {f'G·{n}': ('x', n, f'{tag}_g2_{o[n]}') for n in A.NM}
        F.VARIANTS['O·e170槽'] = ('x', 'e057首轮池', 'e170d_shapefirst_vhfollow')
        keys, OK, SIG, FORM, _ = F.load_dev()
    base = ['O·e170槽' if n == 'e057首轮池' else n for n in A.NM]
    info = {}
    for n in A.NM:
        T = defaultdict(dict)
        for l in open(f'src/runs/{tag}_g2_{o[n]}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); T[str(t['dialog_id'])][int(t['turn_id'])] = t
        for d, ts in T.items():
            first = True
            for j in sorted(ts):
                t = ts[j]
                if t.get('independent'):
                    info[(n, (d, j))] = 'first' if first else 'later'
                    first = False
                elif not t.get('replayed'):
                    first = False
    def vote(k, extra):
        g = defaultdict(list); pool = list(base) + extra
        for x in pool:
            if SIG[(x, k)] is not None: g[SIG[(x, k)]].append(x)
        if not g: return OK[(base[0], k)]
        best = max(g, key=lambda s: (len(g[s]), -min(pool.index(x) for x in g[s])))
        r = max(g[best], key=lambda x: (FORM[(x, k)], -pool.index(x)))
        return OK[(r, k)]
    def im(ok):
        D = defaultdict(list)
        for k in keys: D[k[0]].append(k)
        return 100 * sum(all(ok[k] for k in ks) for ks in D.values()) / len(D)
    vb = {k: vote(k, []) for k in keys}
    print(f'\n## {split}:e170 池简化数票 {100*np.mean(list(vb.values())):.2f} / IM {im(vb):.2f}')
    for mode in ('first', 'all'):
        vx = {k: vote(k, [f'G·{n}' for n in A.NM if info.get((n, k)) in (('first',) if mode == 'first' else ('first', 'later'))]) for k in keys}
        nfire = sum(1 for (n, k), v in info.items() if mode == 'all' or v == 'first')
        po = 100 * np.mean([any(OK[(x, k)] for x in base) or any(OK[(f'G·{n}', k)] for n in A.NM if info.get((n, k)) in (('first',) if mode == 'first' else ('first', 'later'))) for k in keys])
        print(f'  额外候选({"仅首次关门、无近似" if mode == "first" else "全部关门轮"}):加入 {nfire} 个;QM {100*np.mean(list(vx.values())):.2f}'
              f'(赢 {sum(vx[k] and not vb[k] for k in keys)} / 输 {sum(vb[k] and not vx[k] for k in keys)});IM {im(vx):.2f};pass {po:.2f}')
