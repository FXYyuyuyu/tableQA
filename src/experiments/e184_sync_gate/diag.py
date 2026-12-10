#!/usr/bin/env python3
"""e184 逐链诊断:门控前(原运行)vs 门控后(同步运行)——单链、首轮、追问、上一轮错后 / 对后、独立模式开火次数;
池级(简化数票)基准池 = e170 部署池(槽 3 = e170 链),门控池 = 8 条门控链。train 排错用,dev 描述。"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror']
import anatomy as A
import flip_band as F

ORIG = {'train': dict(A.TRAIN, **{'e057首轮池': 'e170_shapefirst_vhfollow'}),
        'dev': dict(A.DEV, **{'e057首轮池': 'e170d_shapefirst_vhfollow'})}


GT = os.environ.get('GATE_TAG', 'g2')


def main():
    for split in os.environ.get('SPLITS', 'train,dev').split(','):
        o = ORIG[split]; tag = 'e184' if split == 'train' else 'e184d'
        if split == 'train':
            F.VARIANTS = {f'G·{n}': (f'{tag}_{GT}_{o[n]}', n, None) for n in A.NM}
            F.VARIANTS['O·e170槽'] = ('e170_shapefirst_vhfollow', 'e057首轮池', None)
            keys, OK, SIG, FORM = F.load_train()
        else:
            F.VARIANTS = {f'G·{n}': ('x', n, f'{tag}_{GT}_{o[n]}') for n in A.NM}
            F.VARIANTS['O·e170槽'] = ('x', 'e057首轮池', 'e170d_shapefirst_vhfollow')
            keys, OK, SIG, FORM, _ = F.load_dev()
        base_names = ['O·e170槽' if n == 'e057首轮池' else n for n in A.NM]
        gate_names = [f'G·{n}' for n in A.NM]
        ind = {}
        for n in A.NM:
            for l in open(f'src/runs/{tag}_{GT}_{o[n]}/traces.jsonl', encoding='utf-8'):
                t = json.loads(l); ind[(f'G·{n}', (str(t['dialog_id']), int(t['turn_id'])))] = bool(t.get('independent'))
        uk = [k for k in keys if k[1] > 0]; fk = [k for k in keys if k[1] == 0]
        m = lambda n, ks: 100 * np.mean([OK[(n, k)] for k in ks]) if ks else float('nan')
        print(f'\n######## {split}')
        print(f'  {"链":<12}{"单链 原→门控":>16}{"首轮":>14}{"追问":>16}{"上轮错后":>16}{"上轮对后":>16}{"独立轮":>7}{"独立轮 原对→门控对":>20}')
        for b, g in zip(base_names, gate_names):
            w = [k for k in uk if not OK[(g, (k[0], k[1] - 1))]]; r = [k for k in uk if OK[(g, (k[0], k[1] - 1))]]
            wo = [k for k in uk if not OK[(b, (k[0], k[1] - 1))]]; ro = [k for k in uk if OK[(b, (k[0], k[1] - 1))]]
            ik = [k for k in uk if ind.get((g, k))]
            print(f'  {b[:12]:<12}{m(b, keys):>8.2f}→{m(g, keys):<7.2f}{m(b, fk):>7.2f}→{m(g, fk):<6.2f}{m(b, uk):>8.2f}→{m(g, uk):<7.2f}'
                  f'{m(b, wo):>8.1f}→{m(g, w):<7.1f}{m(b, ro):>8.1f}→{m(g, r):<7.1f}{len(ik):>7}{sum(OK[(b, k)] for k in ik):>11}→{sum(OK[(g, k)] for k in ik):<6}')
        def vote(pool, k):
            gg = defaultdict(list)
            for n in pool:
                if SIG[(n, k)] is not None: gg[SIG[(n, k)]].append(n)
            if not gg: return OK[(pool[0], k)]
            best = max(gg, key=lambda s: (len(gg[s]), -min(pool.index(n) for n in gg[s])))
            r = max(gg[best], key=lambda n: (FORM[(n, k)], -pool.index(n)))
            return OK[(r, k)]
        def im(ok):
            D = defaultdict(list)
            for k in keys: D[k[0]].append(k)
            return 100 * sum(all(ok[k] for k in ks) for ks in D.values()) / len(D)
        vb = {k: vote(base_names, k) for k in keys}; vg = {k: vote(gate_names, k) for k in keys}
        oracle = lambda pool: 100 * np.mean([any(OK[(n, k)] for n in pool) for k in keys])
        print(f'  池(简化数票):e170 池 {100*np.mean(list(vb.values())):.2f} / IM {im(vb):.2f} → 门控池 {100*np.mean(list(vg.values())):.2f} / IM {im(vg):.2f};'
              f'赢 {sum(vg[k] and not vb[k] for k in keys)} / 输 {sum(vb[k] and not vg[k] for k in keys)};pass@8 {oracle(base_names):.2f} → {oracle(gate_names):.2f}')


if __name__ == '__main__':
    main()
