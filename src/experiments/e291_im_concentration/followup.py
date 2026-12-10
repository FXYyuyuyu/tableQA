#!/usr/bin/env python3
"""e291 首轮答对的对话里,追问错在哪:上一轮提交对 / 错(级联)× 池里有无正解 × 正确簇票数。部署预测 = e286(叠加 H1b,官方测试库口径)。"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e291_im_concentration'), os.path.join(REPO, 'src/experiments/e273_select_train')]
import conc as C


def main():
    import sel as S
    T = S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')
    sub = C.load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, 'src/experiments/e286_em_select/pred_e286_em6.sql'))
    with ProcessPoolExecutor(16) as ex: ok = list(ex.map(C.ts, [(s, r['gold'], r['db_id']) for s, r in zip(sub, C.R)], chunksize=8))
    D = defaultdict(list)
    for q, r in enumerate(C.R): D[r['dialog_id']].append(q)
    c = Counter(); n1 = 0
    for qs in D.values():
        if not ok[qs[0]]: continue
        n1 += 1
        for a, b in zip(qs, qs[1:]):
            if ok[b]: continue
            t = T[b]; cands = [x for x in t['cands']]
            if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
            vs = Counter(); okv = 0
            for x in cands:
                e = S.exq(x['sql'], t['db'])
                if e: vs[e['sig']] += 1
                okv += x['ok']
            c[('上一轮提交对' if ok[a] else '上一轮提交错', '池无正解' if okv == 0 else f'正解 {min(okv, 4)}{"+" if okv >= 4 else ""} 票')] += 1
    single = sum(1 for qs in D.values() if ok[qs[0]] and sum(not ok[q] for q in qs) == 1)
    print(f'首轮对 {n1} 段;其中只错一轮 {single} 段;这些对话里错的追问轮:')
    for k, v in sorted(c.items(), key=lambda kv: (kv[0][0], kv[0][1])): print(f'   {k[0]} · {k[1]}:{v}')


if __name__ == '__main__':
    main()
