#!/usr/bin/env python3
"""e220:CoSQL dev 上 8 条池链(e170 池组成)逐轮答案 → A7 门控用的池映射(键 = 库 \\x1f 截至该轮的问句序列)。"""
import json, os, sys
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
RUNS = ['e220c_e055fp', 'e220c_plan2', 'e220c_edit', 'e220c_e170', 'e220c_e005', 'e220c_e007', 'e220c_chainrw', 'e220c_compedit']
D = load_dialogues('cosql', 'dev'); T = {}
for r in RUNS:
    for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); T[(r, int(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
M = {}
for i, d in enumerate(D):
    it = d['interaction']
    for j in range(len(it)):
        M[d['database_id'] + '\x1f' + '\x1f'.join(x['utterance'] for x in it[:j + 1])] = [T[(r, i, j)] for r in RUNS]
json.dump(M, open('src/experiments/e220_cosql/pool_map_cosql_dev.json', 'w'), ensure_ascii=False); print(len(M))
