#!/usr/bin/env python3
"""e291 只错首轮的对话(修好首轮即整段对):首轮提交与 gold 的差别类型 × 池里有无正解。"""
import os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e291_im_concentration'), os.path.join(REPO, 'src/experiments/e273_select_train')]
import conc as C
import wall as W


def main():
    import sel as S
    T = S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')
    sub = C.load(os.path.join(REPO, 'src/experiments/e286_em_select/pred_e286_em6.sql'))
    with ProcessPoolExecutor(16) as ex: ok = list(ex.map(C.ts, [(s, r['gold'], r['db_id']) for s, r in zip(sub, C.R)], chunksize=8))
    D = defaultdict(list)
    for q, r in enumerate(C.R): D[r['dialog_id']].append(q)
    c = Counter(); n = 0
    for qs in D.values():
        if ok[qs[0]] or any(not ok[q] for q in qs[1:]): continue
        n += 1; b = qs[0]; t = T[b]
        has = any(x['ok'] for x in t['cands']) or bool(t.get('route') and t['route']['ok'])
        c[('池有正解' if has else '池无正解', W.kind(sub[b], C.R[b]['gold'], C.R[b]['db_id']))] += 1
    print(f'只错首轮的对话 {n} 段:')
    for k, v in sorted(c.items()): print(f'   {k[0]} · {k[1]}:{v}')


if __name__ == '__main__':
    main()
