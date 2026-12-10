#!/usr/bin/env python3
"""e333 步骤 1c:在正式栈输出(e329 现役 + NOR4PREF)上重算：错轮里 胜簇内有 TS 对成员(同簇代表错)/ 异簇有正解 / 池无正解;及 IM 可收。"""
import sys
from collections import Counter, defaultdict
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e331_divergence_repair')
from diag import S, load, labels
P = {'CoSQL dev': 'src/experiments/e329_select_audit/pred_e329cr_em.sql', 'SParC dev': 'src/experiments/e329_select_audit/pred_e329sr_em.sql'}

if __name__ == '__main__':
    for nm, pf in P.items():
        T = load(nm)
        blocks = [b.split('\n') for b in open(pf).read().strip('\n').split('\n\n')]
        by = defaultdict(list)
        for t in T: by[t['did']].append(t)
        dids = list(dict.fromkeys(t['did'] for t in T)); assert len(dids) == len(blocks), (len(dids), len(blocks))
        pred = {}
        for d, b in zip(dids, blocks):
            ts_ = sorted(by[d], key=lambda t: t['tid']); assert len(ts_) == len(b), d
            for t, s in zip(ts_, b): pred[(d, t['tid'])] = s
        L = labels(nm, {(pred[(t['did'], t['tid'])], t['gold'], t['db']) for t in T})
        ok = {(t['did'], t['tid']): L[(pred[(t['did'], t['tid'])], t['gold'], t['db'])] for t in T}
        D = defaultdict(list)
        for k, o in ok.items(): D[k[0]].append(o)
        single = {d for d, v in D.items() if sum(not o for o in v) == 1}
        C = Counter(); H = Counter()
        for t in T:
            k = (t['did'], t['tid'])
            if ok[k]: continue
            e = S.exq(pred[k], t['db']); sig = e['sig'] if e else None
            mem = [c for c in t['cands'] if (S.exq(c['sql'], t['db']) or {}).get('sig') == sig] if sig is not None else []
            ty = '同簇代表错' if any(c['ok'] for c in mem) else '异簇有正解' if any(c['ok'] for c in t['cands']) else '池无正解'
            C[ty] += 1; H[ty] += t['did'] in single
        nq = len(ok); nd = len(D)
        print(f'{nm} 正式栈 QM-TS {100*sum(ok.values())/nq:.2f} IM-TS {100*sum(all(v) for v in D.values())/nd:.2f};错轮 ' +
              ' / '.join(f'{k} {C[k]}(IM 可收 {H[k]} = +{100*H[k]/nd:.2f})' for k in ('同簇代表错', '异簇有正解', '池无正解')), flush=True)
