#!/usr/bin/env python3
"""e316 P3 评估(复刻栈 sel.select,不剪枝;dev 带路由、官方 TS;train 自造测试库):共享设计空间各变体的
池 QM / IM / 追问、8 链平均单链追问、追问 pass@8、追问两两一致率,对不同步与对冻结(τ=5 只换 SQL 行)的轮 / 整段赢输。"""
import os, sys
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, os.path.join(REPO, 'src/experiments/e316_paper_runs'))
import p0_core as P                                   # 复用 load / pick / metr / wl / sigm / agree
S, ES = P.S, P.ES
VARS = {'dev': [('不同步(τ=∞)', None), ('τ=0 总是', 'e316d0'), ('τ=3', 'e316d3'), ('τ=4', 'e316d4'), ('τ=5 冻结', 'e313b'), ('τ=6', 'e316d6'),
                ('τ=7', 'e316d7'), ('τ=5 整块回复', 'e316db'), ('τ=5 只留 SQL', 'e316ds')],
        'train': [('不同步(τ=∞)', None), ('τ=0 总是', 'e247t0'), ('τ=3', 'e316t3'), ('τ=4', 'e247t4'), ('τ=5 冻结', 'e247t5'), ('τ=6', 'e247t6'),
                  ('τ=7', 'e247t7'), ('τ=8', 'e247t8'), ('τ=5 整块回复', 'e316tb'), ('τ=5 只留 SQL', 'e316ts')]}


def load(sp, tag):
    if tag is None: return P.load(sp, False)
    if (sp, tag) == ('dev', 'e313b') or (sp, tag) == ('train', 'e247t5'): return P.load(sp, True)
    runs = [f'{tag}_{c}' for c in P.runs(sp, False)]
    if not all(os.path.exists(f'src/runs/{r}/traces.jsonl') for r in runs): return None
    if sp == 'train': return ES.label(S.prepare('train', runs=runs, tag=f'e316p3_{tag}'))
    return S.prepare('dev', P.ROUTE, runs=runs, tag=f'e316p3_{tag}')


def main():
    for sp in ('train', 'dev'):
        print(f'\n######## {sp}(复刻栈)', flush=True)
        base = ref = None; rows = []
        for lab, tag in VARS[sp]:
            T = load(sp, tag)
            if T is None: print(f'  {lab:<14} 缺运行,跳过', flush=True); continue
            q = P.pick(T); m = P.metr(T, q); ok = P.okm(T); tid = np.array([t['tid'] for t in T]); fu = tid > 0
            A, _ = P.agree(P.sigm(T), ok, fu); off = ~np.eye(8, dtype=bool)
            if tag is None: base = q
            if lab.startswith('τ=5 冻结'): ref = q
            w0 = P.wl(T, base, q) if base is not None else None; w5 = P.wl(T, ref, q) if ref is not None else None
            print(f'  {lab:<14} 池 QM {m["QM"]:.2f} IM {m["IM"]:.2f} 追问 {m["FU"]:.2f} | 单链均值追问 {100 * ok[fu].mean():.2f} | 追问 pass@8 {100 * ok[fu].any(1).mean():.2f}'
                  f' | 追问两两一致 {100 * A[off].mean():.1f}% | 对不同步 轮 {w0[0]}/{w0[1]} 整段 {w0[2]}/{w0[3]}'
                  + (f' | 对冻结 轮 {w5[0]}/{w5[1]} 整段 {w5[2]}/{w5[3]}' if w5 else ''), flush=True)


if __name__ == '__main__':
    main()
