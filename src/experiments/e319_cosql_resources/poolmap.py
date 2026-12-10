#!/usr/bin/env python3
"""e319 A7 门控池映射(同 e316 cosql_prep.py poolmap,运行名由参数给):键 = 库 \\x1f 截至该轮的问句序列,值 = 其余 7 链该轮答案。
用法:poolmap.py <输出 json> <运行名 ×7(槽序,不含 A7)>"""
import json, os, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path[:0] = [REPO, 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
out, runs = sys.argv[1], sys.argv[2:]
D = load_dialogues('cosql', 'dev'); T = {}
for r in runs:
    for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); T[(r, int(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
M = {}
for i, d in enumerate(D):
    it = d['interaction']
    for j in range(len(it)):
        M[d['database_id'] + '\x1f' + '\x1f'.join(x['utterance'] for x in it[:j + 1])] = [T[(r, i, j)] for r in runs]
json.dump(M, open(out, 'w'), ensure_ascii=False); print(f'A7 门控池映射 {len(M)} 键 → {out}')
