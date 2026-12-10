#!/usr/bin/env python3
"""e298:dev 无解轮中最近候选只差 T / G / WC+S 的实例(问句、上一轮问句、最近候选、gold)。"""
import os, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e286_em_select'), os.path.join(REPO, 'src/experiments/e298_hard_turns')]
import components as C


def main():
    import em_class as EC
    S, T = EC.load('dev'); by = {(t['did'], t['tid']): t for t in T}; shown = {}
    for t in T:
        cands = [dict(x) for x in t['cands']]
        if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
        if any(x['ok'] for x in cands): continue
        g = C.comp(t['gold'])
        if g is None: continue
        best = min(((x, C.diff(C.comp(x['sql']), g)) for x in [S.select(t)] + cands if C.comp(x['sql'])), key=lambda z: len(z[1]))
        k = '+'.join(best[1])
        if k not in ('T', 'G', 'WC+S', 'P+T') or shown.get(k, 0) >= 5: continue
        shown[k] = shown.get(k, 0) + 1
        p = by.get((t['did'], t['tid'] - 1))
        print(f'[{k}] [{t["db"]}] 轮{t["tid"]} {t["q"]}' + (f'\n   上一轮问句: {p["q"]}' if p else ''))
        print(f'   最近候选: {best[0]["sql"][:170]}\n   gold    : {t["gold"][:170]}')


if __name__ == '__main__':
    main()
