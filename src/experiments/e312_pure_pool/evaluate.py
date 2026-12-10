#!/usr/bin/env python3
"""e312 评估:现役池 vs 纯范式池(都为同步共识运行),复刻栈不剪枝;train 自造测试库口径,dev 官方口径(dev 另有完整部署栈脚本 run_dev_eval.sh)。
另做逐槽归因:现役池中第 k 槽换成纯范式池的同槽运行(其余不变),报 QM / 整段 与 赢 / 输。"""
import os, sys
import numpy as np
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e289_new_chains')]
NEW = {'train': {0: 'e312t_p0', 3: 'e312t_p3', 5: 'e312t_p5'}, 'dev': {0: 'e312d_p0', 3: 'e312d_p3', 5: 'e312d_p5', 7: 'e312d_p7'}}
NAME = {0: '首轮失败经验', 3: '答案形状 + 取值提示 + 形状修正', 5: 'A7 门控 + 形状修正', 7: '形状修正'}


def pools(sp):
    import sel as S
    cur = [('e247t5_' if sp == 'train' else 'e241_') + c for c in S.CH[sp]]
    pure = ['e312s_' + (NEW[sp].get(i) or c) for i, c in enumerate(S.CH[sp])]
    return S, cur, pure


def load(S, sp, runs, tag):
    import eval_slot as ES
    if sp == 'train': return ES.label(S.prepare('train', runs=runs, tag=tag))
    return S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl', runs=runs, tag=tag)


def score(S, T):
    q = [S.select(t, prune=False)['ok'] for t in T]
    D = defaultdict(list)
    for i, t in enumerate(T): D[t['did']].append(i)
    return q, 100 * np.mean(q), 100 * np.mean([all(q[i] for i in v) for v in D.values()]), 100 * np.mean([q[i] for i, t in enumerate(T) if t['tid'] == 0])


def main():
    for sp in ('train', 'dev'):
        S, cur, pure = pools(sp)
        qc, a, b, f = score(S, load(S, sp, cur, None if sp == 'train' else None))
        print(f'== {sp}:现役池 QM {a:.2f} 整段 {b:.2f} 首轮 {f:.2f}', flush=True)
        qp, a2, b2, f2 = score(S, load(S, sp, pure, 'e312_pure'))
        print(f'   纯范式池 QM {a2:.2f} 整段 {b2:.2f} 首轮 {f2:.2f} | 对现役 赢/输 {sum(y and not x for x, y in zip(qc, qp))}/{sum(x and not y for x, y in zip(qc, qp))}', flush=True)
        if sp == 'train':
            ok = a2 - a >= -0.5 and b2 - b >= -0.5
            print(f'   判据(ΔQM ≥ −0.5 且 Δ整段 ≥ −0.5):ΔQM {a2-a:+.2f} Δ整段 {b2-b:+.2f} ⇒ {"采用纯范式池" if ok else "看逐槽归因"}', flush=True)
        for k, r in NEW[sp].items():
            runs = list(cur); runs[k] = 'e312s_' + r
            qk, ak, bk, fk = score(S, load(S, sp, runs, f'e312_swap{k}'))
            print(f'   归因 槽{k} 去掉「{NAME[k]}」:QM {ak:.2f}({ak-a:+.2f}) 整段 {bk:.2f}({bk-b:+.2f}) 首轮 {fk:.2f} | 赢/输 {sum(y and not x for x, y in zip(qc, qk))}/{sum(x and not y for x, y in zip(qc, qk))}', flush=True)


if __name__ == '__main__':
    main()
