#!/usr/bin/env python3
"""e326 步骤 5b:悬挂连表 —— gold / 胜者出现率;候选级删除(投票前)四缓存 改对改错 与 ΔQM/ΔIM(复刻栈)。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e278_train_testsuite', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
import tsjudge as TJ
from repr_gap import CACHES
from repr_rule import metr
from dangling import drop_dangling, has_dangling
TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')


def jdev(a):
    from first_error import ts
    sys.path.insert(0, os.path.join(REPO, 'src/experiments/e163_first_error'))
    return a, bool(ts(a))


def jtr(a): return a, TJ.judge(a)[1][1]


if __name__ == '__main__':
    sys.path.insert(0, os.path.join(REPO, 'src/experiments/e163_first_error'))
    for nm, f in CACHES.items():
        T = f(); gd = sum(has_dangling(t['gold']) for t in T)
        base = [S.select(t, prune=False, use_route=False) for t in T]
        wd = sum(has_dangling(c['sql']) for c in base)
        jobs = sorted({(drop_dangling(c['sql']), t['gold'], t['db']) for t in T for c in t['cands'] if c['sql'] and has_dangling(c['sql'])})
        with ProcessPoolExecutor(16) as ex: OK = dict(ex.map(jtr if 'train' in nm else jdev, jobs, chunksize=8))
        cw = cl = 0
        T2 = json.loads(json.dumps(T))
        for t in T2:
            for c in t['cands']:
                if c['sql'] and has_dangling(c['sql']):
                    n = drop_dangling(c['sql']); o = OK[(n, t['gold'], t['db'])]; cw += o and not c['ok']; cl += c['ok'] and not o; c['sql'] = n; c['ok'] = o
        ch = [S.select(t, prune=False, use_route=False) for t in T2]
        bq, bi, BD = metr(T, [c['ok'] for c in base]); q, i, VD = metr(T2, [c['ok'] for c in ch])
        w = sum(y['ok'] and not x['ok'] for x, y in zip(base, ch)); l = sum(x['ok'] and not y['ok'] for x, y in zip(base, ch))
        dw = sum(all(VD[d]) and not all(BD[d]) for d in BD); dl = sum(all(BD[d]) and not all(VD[d]) for d in BD)
        print(f'{nm:12s} gold 悬挂 {100*gd/len(T):.1f}% 胜者悬挂 {100*wd/len(T):.1f}% | 候选改对/改错 {cw}/{cl} | 轮 {w}/{l} 段 {dw}/{dl} Δ {q-bq:+.2f}/{i-bi:+.2f}', flush=True)
