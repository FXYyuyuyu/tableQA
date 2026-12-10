#!/usr/bin/env python3
"""e326 步骤 4:CoSQL train 镜像上"原库对、TS 错"的胜者(复刻栈)—— 计数、原因粗分(e324 why)、抽样。"""
import json, os, sys, random
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e316_paper_runs', 'src/experiments/e324_result_ref', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from ex_ts_gap import why
if __name__ == '__main__':
    T = json.load(open('src/experiments/e273_select_train/cache_train_e326ts_TS.json'))
    X = []
    for t in T:
        w = S.select(t, prune=False, use_route=False)
        if w['ok']: continue
        gs = (S.exq(t['gold'], t['db']) or {}).get('sig'); ws = (S.exq(w['sql'], t['db']) or {}).get('sig')
        if gs is not None and ws == gs: X.append((t, w))
    c = Counter(why(w['sql'], t['gold'], t['q']) for t, w in X)
    print(f'EX 对 TS 错 {len(X)} 轮(全部错 {sum(1 for t in T if not S.select(t, prune=False, use_route=False)["ok"])}):', c.most_common())
    random.seed(1)
    for t, w in random.sample(X, 30):
        print(f'\n[{why(w["sql"], t["gold"], t["q"])}] {t["db"]} t{t["tid"]} Q: {t["q"][:200]}\n  P: {w["sql"]}\n  G: {t["gold"]}')
