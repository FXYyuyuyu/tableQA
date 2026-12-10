#!/usr/bin/env python3
"""e297 用户第 4 点:首轮 SELECT * 习惯。复刻栈首轮:胜出簇投影具体列、池里另有外层 SELECT * 的候选、两者行数相同(同一批行,只差投影)时改选 *,
改对 / 改错各多少(train 自造测试库 / dev 官方),按 * 候选票数、库分层;反向(胜出 *、另有同行数的具体列候选)也报。"""
import os, re, sys
from collections import Counter, defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e286_em_select')]
star = lambda s: bool(re.match(r'(?is)^\s*select\s+(distinct\s+)?\*\s+from\b', s or ''))


def main():
    import em_class as EC
    for sp in ('train', 'dev'):
        S, T = EC.load(sp)
        c = Counter(); bydb = defaultdict(lambda: [0, 0]); byv = defaultdict(lambda: [0, 0]); n1 = 0; gstar = 0
        for t in T:
            if t['tid'] != 0: continue
            n1 += 1; gstar += star(t['gold'])
            info = {}; ch = S.select(t, info=info)
            cands = [dict(x) for x in t['cands']]
            if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
            ew = S.exq(ch['sql'], t['db'])
            if not ew: continue
            for direction, want in (('改选 *', True), ('改选具体列', False)):
                if star(ch['sql']) == want: continue
                alt = [x for x in cands if star(x['sql']) == want and S.exq(x['sql'], t['db']) and S.exq(x['sql'], t['db'])['n'] == ew['n']]
                if not alt: continue
                a = alt[0]; v = len(alt)
                c[(direction, 'n')] += 1; w = a['ok'] and not ch['ok']; l = ch['ok'] and not a['ok']
                c[(direction, 'w')] += w; c[(direction, 'l')] += l
                if direction == '改选 *':
                    bydb[t['db']][0] += w; bydb[t['db']][1] += l; byv[min(v, 4)][0] += w; byv[min(v, 4)][1] += l
        print(f'== {sp}:首轮 {n1},gold 用 SELECT * {gstar}({100*gstar/n1:.1f}%)')
        for d in ('改选 *', '改选具体列'):
            print(f'   {d}:可改 {c[(d, "n")]} 轮,改对/改错 {c[(d, "w")]}/{c[(d, "l")]}')
        print('   改选 * 按 * 候选数:', {f'{k}{"+" if k == 4 else ""} 票': f'{w}/{l}' for k, (w, l) in sorted(byv.items())})
        print('   改选 * 按库(有变化者):', {db: f'{w}/{l}' for db, (w, l) in sorted(bydb.items(), key=lambda kv: -sum(kv[1])) if w or l})


if __name__ == '__main__':
    main()
