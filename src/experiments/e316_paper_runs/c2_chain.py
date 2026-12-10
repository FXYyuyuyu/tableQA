#!/usr/bin/env python3
"""e316 C2 链级作用(零 GPU):各设置下 8 链平均追问准确率 不同步 → 同步、链级追问改对 / 改错、以及"池在 t−1 全对的对话"里同步对第 t 轮池的影响。"""
import os, sys
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path.insert(0, os.path.join(REPO, 'src/experiments/e316_paper_runs'))
import c2_hedge as H
P, S = H.P, H.S
for name, ri, ti_, ry, ty_, route in H.SET:
    if not all(os.path.exists(f'src/runs/{r}/traces.jsonl') for r in ri + ry): continue
    tr = name.startswith('train'); TI, TY = H.load(ri, ti_, route, tr), H.load(ry, ty_, route, tr)
    oi, oy = P.okm(TI), P.okm(TY); fu = np.array([t['tid'] > 0 for t in TI])
    fix = ((~oi & oy) & fu[:, None]).sum(); brk = ((oi & ~oy) & fu[:, None]).sum()
    print(f'{name:<16} 8 链平均追问 {100*oi[fu].mean():.2f} → {100*oy[fu].mean():.2f}({100*(oy[fu].mean()-oi[fu].mean()):+.2f})| 链级改对/改错 {fix}/{brk}', flush=True)
