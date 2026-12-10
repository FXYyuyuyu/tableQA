#!/usr/bin/env python3
"""e340(零 GPU):e337 候选库的 准确率–同错 前沿。同错 = 与现役 7 链错同答的均值;残差 = 同错 − 由准确率线性预测的同错(越负 = 在该准确率下错得越不同)。"""
import pickle, sys
import numpy as np
for ds, sp, DEP in (('sparc', 'train', 'e216_e055fp_firstA e318t_plan1 e147_edit e170_shapefirst_vhfollow e147_e005 e318t_a7ng e147_chainrw_v2'.split()),
                    ('cosql', 'train', 'e326t_e055fp_lesson e326t_plan1 e326t_edit e326t_e170fix e326t_e005 e326t_a7ng e326t_chainrw'.split())):
    L = pickle.load(open(f'src/experiments/e337_dynamic_pool/lib_{ds}_{sp}.pkl', 'rb')); R = L['runs']; ix = {r: i for i, r in enumerate(R)}
    miss = [d for d in DEP if d not in ix]; print(f'#### {ds} {sp} 库 {len(R)} 链;现役缺 {miss}')
    O = np.array(L['ok'], bool); S = L['sig']; n = O.shape[1]
    Sg = np.array([[hash(s) if s is not None else i * 100003 + j * 7 + 1 for j, s in enumerate(S[i])] for i in range(len(R))], dtype=np.int64)
    dep = [ix[d] for d in DEP if d in ix]
    def sw(a, b):
        al = (~(O[a] & O[b])).sum(); return ((~O[a]) & (~O[b]) & (Sg[a] == Sg[b])).sum() / max(1, al)
    acc = O.mean(1); M = np.array([np.mean([sw(i, d) for d in dep if d != i]) for i in range(len(R))])
    hi = acc >= 0.5
    b = np.polyfit(acc[hi], M[hi], 1); res = M - np.polyval(b, acc)
    print(f'  acc≥50%:{hi.sum()} 链;r(准确率,同错)={np.corrcoef(acc[hi], M[hi])[0, 1]:+.2f};同错 = {b[0]:.2f}·acc{b[1]:+.2f};残差 SD {res[hi].std() * 100:.1f}')
    W = O[dep].sum(0)  # 每轮 7 链对几条
    pool_all_wrong = W == 0
    def show(i, tag=''):
        cf = L['cfg'].get(R[i], {})
        print(f'   {R[i][:40]:40s} acc {100 * acc[i]:5.1f} 同错 {100 * M[i]:5.1f} 残差 {100 * res[i]:+5.1f} 全错救 {int(O[i][pool_all_wrong].sum()):3d} {tag}')
    print('  现役:')
    for i in dep: show(i)
    I = [i for i in np.argsort(res) if acc[i] >= 0.60 and i not in dep][:14]
    print('  acc≥60% 残差最负(在该准确率下错得最不同):')
    for i in I: show(i)
    Hi = [i for i in np.argsort(-acc) if i not in dep][:5]
    print('  最准的库外链:')
    for i in Hi: show(i)
