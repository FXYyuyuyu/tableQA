#!/usr/bin/env python3
"""e291 按库拆 IM-TS:每库对话数、IM、逐轮;只错一轮的对话里错在首轮 / 追问、投影类占比。"""
import os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e291_im_concentration')]
import conc as C
import wall as W


def main():
    sub = C.load(os.path.join(REPO, 'src/experiments/e286_em_select/pred_e286_em6.sql'))
    with ProcessPoolExecutor(16) as ex: ok = list(ex.map(C.ts, [(s, r['gold'], r['db_id']) for s, r in zip(sub, C.R)], chunksize=8))
    D = defaultdict(list)
    for q, r in enumerate(C.R): D[r['dialog_id']].append(q)
    S = defaultdict(Counter)
    for qs in D.values():
        db = C.R[qs[0]]['db_id']; s = S[db]; nw = [q for q in qs if not ok[q]]
        s['dlg'] += 1; s['im'] += not nw; s['turns'] += len(qs); s['ok'] += sum(ok[q] for q in qs)
        if len(nw) == 1:
            s['single'] += 1; s['single_first'] += nw[0] == qs[0]
            s['single_P'] += W.kind(sub[nw[0]], C.R[nw[0]]['gold'], db).startswith('P')
    tot = Counter()
    for s in S.values(): tot.update(s)
    print(f'{"库":<34}{"段":>4}{"IM":>7}{"逐轮":>7}{"只错一轮":>8}{"其中首轮":>8}{"其中投影":>8}')
    for db, s in sorted(S.items(), key=lambda kv: -(kv[1]['dlg'] - kv[1]['im'])):
        print(f'{db:<34}{s["dlg"]:>4}{100*s["im"]/s["dlg"]:>7.1f}{100*s["ok"]/s["turns"]:>7.1f}{s["single"]:>8}{s["single_first"]:>8}{s["single_P"]:>8}')
    print(f'{"合计":<34}{tot["dlg"]:>4}{100*tot["im"]/tot["dlg"]:>7.1f}{100*tot["ok"]/tot["turns"]:>7.1f}{tot["single"]:>8}{tot["single_first"]:>8}{tot["single_P"]:>8}')


if __name__ == '__main__':
    main()
