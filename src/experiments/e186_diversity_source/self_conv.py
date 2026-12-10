#!/usr/bin/env python3
"""e186 补:去耦合门控(GATE_TAG=self)是否仍趋同、池级输在哪。
关门轮:原答案 / 门控答案 = 其余 7 链多数答案的比例;同一轮有几条链同时关门;
池级赢/输轮:改变来自 本轮关门的链 / 关门之后的偏离锚定轮。"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror',
                'src/experiments/e184_sync_gate']
import anatomy as A
import flip_band as F
from diag import ORIG

GT = os.environ.get('GATE_TAG', 'self')


def main():
    for split in ('train', 'dev'):
        o = ORIG[split]; tag = 'e184' if split == 'train' else 'e184d'
        if split == 'train':
            F.VARIANTS = {f'G·{n}': (f'{tag}_{GT}_{o[n]}', n, None) for n in A.NM}
            F.VARIANTS['O·e170槽'] = ('e170_shapefirst_vhfollow', 'e057首轮池', None)
            keys, OK, SIG, FORM = F.load_train()
        else:
            F.VARIANTS = {f'G·{n}': ('x', n, f'{tag}_{GT}_{o[n]}') for n in A.NM}
            F.VARIANTS['O·e170槽'] = ('x', 'e057首轮池', 'e170d_shapefirst_vhfollow')
            keys, OK, SIG, FORM, _ = F.load_dev()
        base = ['O·e170槽' if n == 'e057首轮池' else n for n in A.NM]
        gate = {b: f'G·{n}' for b, n in zip(base, A.NM)}
        uk = [k for k in keys if k[1] > 0]
        ind = {}
        for b, n in zip(base, A.NM):
            for l in open(f'src/runs/{tag}_{GT}_{o[n]}/traces.jsonl', encoding='utf-8'):
                t = json.loads(l); ind[(b, (str(t['dialog_id']), int(t['turn_id'])))] = bool(t.get('independent'))
        def mo(c, k, sg):
            cnt = Counter(sg(m, k) for m in base if m != c and sg(m, k) is not None)
            return cnt.most_common(1)[0][0] if cnt else None
        so = lambda m, k: SIG[(m, k)]; sg = lambda m, k: SIG[(gate[m], k)]
        c = Counter(); nfire = Counter()
        for k in uk:
            f = sum(bool(ind.get((b, k))) for b in base); nfire[min(f, 3)] += f > 0
            for b in base:
                if not ind.get((b, k)): continue
                c['n'] += 1
                c['原=多数'] += SIG[(b, k)] is not None and SIG[(b, k)] == mo(b, k, so)
                c['门=多数'] += SIG[(gate[b], k)] is not None and SIG[(gate[b], k)] == mo(b, k, sg)
                c['对→错'] += OK[(b, k)] and not OK[(gate[b], k)]; c['错→对'] += OK[(gate[b], k)] and not OK[(b, k)]
                c['同轮多链关门'] += f >= 2
        print(f'\n## {split} 去耦合门控 关门 {c["n"]} 次(其中同轮≥2 链同时关 {c["同轮多链关门"]}):原答案=其余多数 {100*c["原=多数"]/c["n"]:.1f}% → 门控后 {100*c["门=多数"]/c["n"]:.1f}%;'
              f'对→错 {c["对→错"]} / 错→对 {c["错→对"]}')
        print('   有关门的追问轮按同时关门链数:' + ' / '.join(f'{a}{"+" if a == 3 else ""} 链 {v}' for a, v in sorted(nfire.items())))
        # 偏离锚定轮:本链本轮未关门,但之前某轮关过门导致答案链不同
        dev_ = Counter()
        for b in base:
            for k in uk:
                if ind.get((b, k)): continue
                if SIG[(b, k)] != SIG[(gate[b], k)]:
                    dev_['n'] += 1; dev_['对→错'] += OK[(b, k)] and not OK[(gate[b], k)]; dev_['错→对'] += OK[(gate[b], k)] and not OK[(b, k)]
        print(f'   非关门轮答案变化 {dev_["n"]}(关门后级联):对→错 {dev_["对→错"]} / 错→对 {dev_["错→对"]}')
        def vote(pool, k):
            gg = defaultdict(list)
            for n in pool:
                if SIG[(n, k)] is not None: gg[SIG[(n, k)]].append(n)
            if not gg: return OK[(pool[0], k)]
            best = max(gg, key=lambda s: (len(gg[s]), -min(pool.index(n) for n in gg[s])))
            return OK[(max(gg[best], key=lambda n: (FORM[(n, k)], -pool.index(n))), k)]
        gn = [gate[b] for b in base]
        for k in keys:
            vb, vg = vote(base, k), vote(gn, k)
            if vb == vg: continue
            fired_here = sum(bool(ind.get((b, k))) for b in base)
            changed = [b[:6] for b in base if SIG[(b, k)] != SIG[(gate[b], k)]]
            src = '本轮关门' if fired_here else '级联'
            print(f'   {"赢" if vg else "输"} {k} 本轮关门链 {fired_here} 答案变化链 {len(changed)} [{src}] ' + ','.join(changed))


if __name__ == '__main__':
    main()
