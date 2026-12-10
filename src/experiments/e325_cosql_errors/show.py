#!/usr/bin/env python3
"""e325:按最小差异类型打印 CoSQL 错轮(问句 / gold / 胜者 / 池内正解)。用法:show.py <类型前缀> [上限]"""
import json, os, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e325_cosql_errors']; sys.path.insert(0, 'src/experiments/e324_result_ref')
import sel as S
from clause_diag import parts
from mindiff import kind
pre, lim = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 60
T = json.load(open('src/experiments/e273_select_train/cache_dev_e316cfz.json')); k = 0
key = {(t['did'], t['tid']): i for i, t in enumerate(T)}
for i, t in enumerate(T):
    w = S.select(t, prune=False, use_route=False)
    if w['ok'] or not kind(parts(w['sql']), parts(t['gold']), w['sql'], t['gold']).startswith(pre): continue
    k += 1
    if k > lim: continue
    okc = next((x['sql'] for x in t['cands'] if x['ok']), None)
    pq = T[key[(t['did'], t['tid'] - 1)]]['q'][:90] if t['tid'] else ''
    print(f'#{i} {t["db"]} j={t["tid"]}' + (f'  上问:{pq}' if pq else '') + f'\n  问 {t["q"][:200]}\n  gold {t["gold"][:170]}\n  胜者 {w["sql"][:170]}' + (f'\n  池正解 {okc[:150]}' if okc else ''))
print('共', k)
