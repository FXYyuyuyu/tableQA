#!/usr/bin/env python3
"""当前部署池(8 条候选)的 pass@k:dev(官方 test-suite 标签)+ train 镜像(原库官方 result_eq)。
三种口径:贪心加入曲线 / 所有 C(8,k) 子集平均(= 随机取 k 条的期望)/ 最优 k 子集(事后)。"""
import itertools, os, sys
import numpy as np
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'src/experiments/e166_type_interaction')
import interaction as I
NM = I.NM; SH = I.A.SHORT
out = {}
for split in ('dev', 'train'):
    D = I.build(split); Y = D['Y']; N = len(Y); C = Y.shape[1]
    out[split] = Y
    print(f'\n######## {split}({N} 轮)  简化数票 {100*D["VOTE"].mean():.2f}')
    print('单链:' + ' / '.join(f'{SH[n]} {100*Y[:,j].mean():.2f}' for j, n in enumerate(NM)))
    chosen, rest = [], list(range(C))
    print(f'{"k":>2} {"贪心加入":<10}{"贪心 pass@k":>11}{"+Δ":>7}{"子集平均":>9}{"最差子集":>9}{"最优子集":>9}  最优子集组成')
    prev = 0
    for k in range(1, C + 1):
        j = max(rest, key=lambda j: Y[:, chosen + [j]].any(1).sum()); chosen.append(j); rest.remove(j)
        g = 100 * Y[:, chosen].any(1).mean()
        subs = [(100 * Y[:, list(s)].any(1).mean(), s) for s in itertools.combinations(range(C), k)]
        vals = np.array([v for v, _ in subs]); best = max(subs)
        print(f'{k:>2} {"+"+SH[NM[j]]:<10}{g:>11.2f}{g-prev:>+7.2f}{vals.mean():>9.2f}{vals.min():>9.2f}{best[0]:>9.2f}  '
              + ','.join(SH[NM[i]] for i in best[1]))
        prev = g
    K = Y.sum(1)
    print('每轮答对的候选数分布:' + ' '.join(f'{c}条:{100*(K==c).mean():.1f}%' for c in range(C + 1)))
np.savez('src/experiments/e166_type_interaction/Y_pool8.npz', dev=out['dev'], train=out['train'], names=np.array(NM))
