#!/usr/bin/env python3
"""e328 步骤 2:e280"获胜簇内按推理时副本细分、改选成员更多的子簇"在 CoSQL(train 镜像 TS 口径 / dev 官方)与 SParC 上复量,
在现役 U/IX/NOJ2 之上;只在另一子簇成员严格多于现役代表所在子簇时改。副本 = 本轮 8 候选字面值 + 原库取值(e280 gen.build),不碰 gold。"""
import os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
os.environ.update(UNCAST='1', UGROUND='1', IXPREF='1', NOJ2='1')
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e278_train_testsuite', 'src/experiments/e286_em_select',
                'src/experiments/e326_cosql_train_mirror', 'src/experiments/e280_subcluster']
import sel as S
from repr_gap import CACHES, winners
from repr_rule import metr
from j5 import work

if __name__ == '__main__':
    for nm in sys.argv[1:] or list(CACHES):
        T = S.set_ctx(CACHES[nm]()); W, jobs, meta = [], [], {}
        for qi, t in enumerate(T):
            ch, mem = winners(t); W.append(ch)
            sqls = sorted({m['sql'] for m in mem if m['sql']})
            if len(sqls) >= 2: meta[qi] = mem; jobs.append((qi, t['db'], sqls, [c['sql'] for c in t['cands'] if c['sql']]))
        with ProcessPoolExecutor(12) as ex: SIG = dict(ex.map(work, jobs, chunksize=2))
        new = list(W); c = Counter()
        for qi, mem in meta.items():
            sub = defaultdict(list)
            for m in mem: sub[SIG[qi].get(m['sql'])].append(m)
            if len(sub) < 2: continue
            cur = next((k for k, v in sub.items() if any(x['sql'] == W[qi]['sql'] for x in v)), None)
            if cur is None: continue
            big = max(sub, key=lambda k: len(sub[k]))
            c['细分'] += 1
            if len(sub[big]) > len(sub[cur]):
                r = S.stage2(sub[big], T[qi]['db'], ctx=T[qi].get('ctx')); new[qi] = r
                c['改'] += 1; c['赢'] += r['ok'] and not W[qi]['ok']; c['输'] += W[qi]['ok'] and not r['ok']
        q0, i0, D0 = metr(T, [w['ok'] for w in W]); q1, i1, D1 = metr(T, [w['ok'] for w in new])
        dw = sum(all(D1[d]) and not all(D0[d]) for d in D0); dl = sum(all(D0[d]) and not all(D1[d]) for d in D0)
        print(f"{nm:12s} 细分 {c['细分']} 改 {c['改']} 轮 {c['赢']}/{c['输']} 段 {dw}/{dl} | {q0:.2f}/{i0:.2f} → {q1:.2f}/{i1:.2f}", flush=True)
