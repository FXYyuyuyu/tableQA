import json, os, sys
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from repr_gap import CACHES
if __name__ == '__main__':
    T = CACHES[sys.argv[1]](); S.set_ctx(T); D = defaultdict(list); R = []
    for t in T:
        box = {}
        orig = S.stage2
        ch = S.select(t, prune=False, use_route=False, info=box)
        cands = t['cands']; mem = [cands[j] for j in box['groups'][box['win']]] if 'win' in box else [ch]
        R.append((t, ch, mem)); D[t['did']].append(ch['ok'])
    n = 0
    for t, ch, mem in R:
        if ch['ok'] or not any(m['ok'] for m in mem): continue
        n += 1; one = sum(not x for x in D[t['did']]) == 1
        print(f"\n{'[单错段] ' if one else ''}{t['db']} d{t['did']} t{t['tid']} Q: {t['q'][:150]}\n  代表: {ch['sql']}")
        for m in list({m['sql']: m for m in mem if m['ok']}.values())[:2]: print(f"  对 : {m['sql']}")
        print(f"  G : {t['gold']}")
    print('合计', n)
