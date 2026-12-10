import json, os, sys
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e324_result_ref', 'src/experiments/e325_cosql_errors']
import sel as S
from mindiff import kind
from clause_diag import parts
if __name__ == '__main__':
    T = json.load(open('src/experiments/e273_select_train/cache_dev_e316cfz.json'))
    W = [S.select(t, prune=False, use_route=False) for t in T]; D = defaultdict(list)
    for t, w in zip(T, W): D[t['did']].append(w['ok'])
    for t, w in zip(T, W):
        if w['ok'] or sum(not x for x in D[t['did']]) != 1: continue
        p, g = parts(w['sql']), parts(t['gold'])
        if kind(p, g, w['sql'], t['gold']).startswith('WHERE'):
            print(f"\n{t['db']} d{t['did']} t{t['tid']} 池有对={any(c['ok'] for c in t['cands'])}\n Q: {t['q'][:200]}\n P-only: {sorted(p['where']-g['where'])}\n G-only: {sorted(g['where']-p['where'])}")
