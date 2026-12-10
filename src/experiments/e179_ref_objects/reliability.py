#!/usr/bin/env python3
"""e179:上一轮可靠性信号(不看 gold)能否区分"本链上一轮答对 / 答错",以及按信号在 A5(给上一轮 SQL)与 A5i(不给)之间切换的离线模拟。
信号(都在上一轮上算):
  S_pool  现役 8 链中与本链(A5)上一轮执行结果相同的链数(0–8;需要池逐轮同步运行)
  S_pair  A5 与 A5i 上一轮结果是否相同(两条链同步运行即可)
  S_empty 上一轮结果为空 / 报错
离线模拟:追问轮若 信号 ≥ θ 用 A5 本轮答案,否则用 A5i 本轮答案(两者首轮相同;忽略切换对后续历史的影响,属近似)。
θ 在 train 上选,dev 只报。"""
import os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror']
import anatomy as A
import flip_band as F


def auc(pos, neg):
    if not pos or not neg: return float('nan')
    s = 0.0
    for p in pos:
        s += sum(1.0 if p > n else 0.5 if p == n else 0.0 for n in neg)
    return s / (len(pos) * len(neg))


def load(split):
    if split == 'train':
        F.VARIANTS = {'A5': ('e178_opfirst_a5', 'e055首轮池', None), 'A5i': ('e178_opfirst_a5i', 'e055首轮池', None)}
        return F.load_train()
    F.VARIANTS = {'A5': ('x', 'e055首轮池', 'e178d_opfirst_a5'), 'A5i': ('x', 'e055首轮池', 'e178d_opfirst_a5i')}
    keys, OK, SIG, FORM, _ = F.load_dev()
    return keys, OK, SIG, FORM


def main():
    TH = None
    for split in ('train', 'dev'):
        keys, OK, SIG, FORM = load(split)
        uk = [k for k in keys if k[1] > 0]
        prev = lambda k: (k[0], k[1] - 1)
        sig = {
            'S_pool': lambda p: sum(SIG[(n, p)] is not None and SIG[(n, p)] == SIG[('A5', p)] for n in A.NM),
            'S_pair': lambda p: int(SIG[('A5', p)] is not None and SIG[('A5', p)] == SIG[('A5i', p)]),
            'S_empty': lambda p: int(not (SIG[('A5', p)] is None or SIG[('A5', p)] == ())),
        }
        print(f'\n######## {split}:追问 {len(uk)} 轮;A5 上一轮对 {sum(OK[("A5", prev(k))] for k in uk)}')
        for name, f in sig.items():
            pos = [f(prev(k)) for k in uk if OK[('A5', prev(k))]]; neg = [f(prev(k)) for k in uk if not OK[('A5', prev(k))]]
            print(f'  {name:<8} 预测"A5 上一轮对"的 AUC {auc(pos, neg):.3f}')
        # S_pool 分层:上一轮对的比例、A5 / A5i 本轮正确率
        print('  S_pool 分层(上一轮与 A5 一致的链数):')
        for lo, hi in ((0, 2), (3, 4), (5, 6), (7, 8)):
            ks = [k for k in uk if lo <= sig['S_pool'](prev(k)) <= hi]
            if not ks: continue
            print(f'    {lo}–{hi}:{len(ks):>4} 轮;A5 上一轮对 {100*np.mean([OK[("A5", prev(k))] for k in ks]):5.1f}%;'
                  f'本轮 A5 {100*np.mean([OK[("A5", k)] for k in ks]):5.1f}% / A5i {100*np.mean([OK[("A5i", k)] for k in ks]):5.1f}%')
        # 切换模拟
        fk = [k for k in keys if k[1] == 0]
        def mix(th, sname='S_pool'):
            return {k: (OK[('A5', k)] if k[1] == 0 or sig[sname](prev(k)) >= th else OK[('A5i', k)]) for k in keys}
        base5 = 100 * np.mean([OK[('A5', k)] for k in keys]); base5i = 100 * np.mean([OK[('A5i', k)] for k in keys])
        print(f'  单链:A5 {base5:.2f} / A5i {base5i:.2f}')
        rows = []
        for th in range(0, 10):
            m = mix(th); rows.append((th, 100 * np.mean(list(m.values()))))
        print('  按 S_pool ≥ θ 用 A5,否则 A5i:' + ' '.join(f'θ={t}:{v:.2f}' for t, v in rows))
        if split == 'train':
            TH = max(rows, key=lambda r: r[1])[0]
            print(f'  train 选 θ = {TH}')
        m = mix(TH)
        # 同错率与上一轮错后恢复
        for k in keys:
            OK[('MIX', k)] = m[k]
            SIG[('MIX', k)] = SIG[('A5', k)] if k[1] == 0 or sig['S_pool'](prev(k)) >= TH else SIG[('A5i', k)]
        def co(a):
            v = []
            for b in A.NM:
                ks = [k for k in keys if not OK[(a, k)] and not OK[(b, k)]]
                v.append(100 * sum(SIG[(a, k)] is not None and SIG[(a, k)] == SIG[(b, k)] for k in ks) / max(len(ks), 1))
            return np.mean(v)
        for n in ('A5', 'A5i', 'MIX'):
            w = [k for k in uk if not OK[(n, prev(k))]]; r = [k for k in uk if OK[(n, prev(k))]]
            print(f'  {n:<4} 单链 {100*np.mean([OK[(n, k)] for k in keys]):.2f};追问 {100*np.mean([OK[(n, k)] for k in uk]):.2f};'
                  f'上一轮错后 {100*np.mean([OK[(n, k)] for k in w]):.1f}% / 上一轮对后 {100*np.mean([OK[(n, k)] for k in r]):.1f}%;同错率 {co(n):.1f}')


if __name__ == '__main__':
    main()
