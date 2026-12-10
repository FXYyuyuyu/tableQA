import json, os, sys
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from repr_gap import winners, CACHES
if __name__ == '__main__':
    T = CACHES[sys.argv[1]]()
    R = [(t,) + winners(t) for t in T]; D = defaultdict(list)
    for t, ch, mem in R: D[t['did']].append(ch['ok'])
    for t, ch, mem in R:
        if ch['ok'] or sum(not x for x in D[t['did']]) != 1 or not any(m['ok'] for m in mem): continue
        print(f"\n{t['db']} d{t['did']} t{t['tid']} Q: {t['q'][:150]}\n  代表: {ch['sql']}")
        for m in {m['sql']: m for m in mem if m['ok']}.values(): print(f"  对 : {m['sql']}")
        print(f"  G : {t['gold']}")
