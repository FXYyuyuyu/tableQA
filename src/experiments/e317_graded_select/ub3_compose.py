#!/usr/bin/env python3
"""e317 UB3:按子句投票合成的上界(用户第 3 条:先算池内无解轮上能救回多少;上界只有一两段就放弃)。
每轮合成两种:子句级(各子句整体取多数)/ 合取项级(WHERE 逐合取项过半保留)。报:
可执行率、"新答案"(执行签名不在池内)率、合成对率;池内无解轮上合成对(上界);复刻栈答对轮上合成错(风险);按胜簇票数分层。"""
import sys
from collections import Counter
import numpy as np
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e317_graded_select')
import lib as L
import syn as Y


def main(name):
    T = L.load(name); sp = L.POOLS[name][0]
    b = np.array([L.base_pick(t)['ok'] for t in T]); anyok = np.array([any(c['ok'] for c in t['cands']) for t in T])
    win = np.array([len(L.clusters(t)[0][1]) if L.clusters(t) else 0 for t in T])
    for conj in (False, True):
        C = []
        for t in T:
            pk = L.base_pick(t)['slot']; pre = next(j for j, c in enumerate(t['cands']) if c['slot'] == pk)
            C.append(Y.compose(t, prefer=pre, conj=conj))
        jobs = sorted({(c['sql'], t['gold'], t['db']) for c, t in zip(C, T) if c and L.res(c['sql'], t['db']) is not None})
        OK = L.judge_jobs(sp, jobs)
        ex = np.array([bool(c) and L.res(c['sql'], t['db']) is not None for c, t in zip(C, T)])
        new = np.array([e and L.res(c['sql'], t['db'])['sig'] not in {(L.res(x['sql'], t['db']) or {}).get('sig') for x in t['cands']} for c, t, e in zip(C, T, ex)])
        ok = np.array([e and OK[(c['sql'], t['gold'], t['db'])] for c, t, e in zip(C, T, ex)])
        nm = '合取项级' if conj else '子句级'
        print(f'== {name} {nm}:可合成且可执行 {ex.sum()}/{len(T)},新答案 {new.sum()};合成对 {ok.sum()}(复刻栈 {b.sum()})')
        print(f'   池内无解 {(~anyok).sum()} 轮:合成对 {(ok & ~anyok).sum()}(上界,= {100 * (ok & ~anyok).sum() / len(T):.2f}pp);其中新答案 {(ok & ~anyok & new).sum()}')
        print(f'   新答案 {new.sum()}:对 {(new & ok).sum()} / 错 {(new & ~ok).sum()};复刻栈错且合成新答案对 {(new & ok & ~b).sum()},复刻栈对而合成新答案(若替换即改坏){(new & b).sum()}')
        for lo, hi in ((1, 2), (3, 3), (4, 4), (5, 8)):
            m = (win >= lo) & (win <= hi)
            print(f'   胜簇 {lo}-{hi} 票 {m.sum():4d} 轮:复刻栈对 {(b & m).sum():4d} 合成对 {(ok & m).sum():4d} 新答案 {(new & m).sum():3d}(对 {(new & ok & m).sum()})'
                  f' 池内无解 {(~anyok & m).sum():3d}(合成救 {(ok & ~anyok & m).sum()})')
        if conj is False:
            ex_ = [(t, c) for t, c, o, a in zip(T, C, ok, anyok) if o and not a][:6]
            for t, c in ex_: print('   例(无解轮合成对):', t['did'], t['tid'], '|', t['q'][:70], '|', c['sql'][:150])


if __name__ == '__main__':
    for nm in sys.argv[1:] or ['train']: main(nm)
