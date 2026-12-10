#!/usr/bin/env python3
"""e326:CoSQL train 镜像池(600 段 / 2058 轮)→ 选择缓存(UNCAST=1,同正式栈)+ 自造测试库 TS 标签(e278 suite_train;缺副本的库退化为原库口径)。
输出 cache_train_e326ts.json(e273 目录,c['ok']=原库口径)与 ts_labels_e326.json;另写 cache_train_e326ts_TS.json(c['ok']=TS 口径)。"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
os.environ['UNCAST'] = '1'
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e278_train_testsuite', 'src/experiments/e273_select_train']
import tsjudge as TJ
import sel as S
TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
K = ['e055fp_lesson', 'plan2', 'edit', 'e170fix', 'e005', 'a7ng', 'chainrw', 'compedit']

if __name__ == '__main__':
    T = S.prepare('train', runs=[f'e326ts_e326t_{k}' for k in K], tag='e326ts')
    jobs = sorted({(c['sql'], t['gold'], t['db']) for t in T for c in t['cands'] if c['sql']})
    with ProcessPoolExecutor(16) as ex: RES = dict(ex.map(TJ.judge, jobs, chunksize=8))
    json.dump({'\x1f'.join(a): int(v[1]) for a, v in RES.items()}, open('src/experiments/e326_cosql_train_mirror/ts_labels_e326.json', 'w'))
    TT = json.loads(json.dumps(T))
    for t in TT:
        for c in t['cands']: c['ok'] = bool(c['sql']) and bool(RES[(c['sql'], t['gold'], t['db'])][1])
    json.dump(TT, open('src/experiments/e273_select_train/cache_train_e326ts_TS.json', 'w'), ensure_ascii=False)
    from collections import defaultdict
    for nm, X in (('原库', T), ('TS', TT)):
        sub = [S.select(t, prune=False, use_route=False) for t in X]; D = defaultdict(list)
        for t, c in zip(X, sub): D[t['did']].append(c['ok'])
        print(f'{nm} 口径 复刻栈 QM {100*sum(c["ok"] for c in sub)/len(X):.2f} IM {100*sum(all(v) for v in D.values())/len(D):.2f}', flush=True)
