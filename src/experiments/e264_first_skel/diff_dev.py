#!/usr/bin/env python3
"""e264/e266 dev 首轮:两阶段相对 e262 同引擎基线 SQL 改变的轮(TS 判对)。用法:diff_dev.py <变体前缀> <链>"""
import json, os, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e163_first_error', 'src/experiments/e248_ops_check']
V, C = sys.argv[1], sys.argv[2]; sys.argv = sys.argv[:1] + ['dev']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from first_error import ts
import opdiff as O
F = lambda r: {str(t['dialog_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl')) if t['turn_id'] == 0}
B = F('e262_base_e055fp' if C == 'e055fp' else 'e262_none_e170'); X = F(f'{V}_{C}')
cnt = Counter(); kinds = Counter()
for k in sorted(B, key=int):
    b, x = B[k]['pred_sql'] or '', X[k]['pred_sql'] or ''
    if b == x: continue
    g, db = B[k]['gold'], B[k]['db_id']; ob, ox = bool(ts((b, g, db))), bool(ts((x, g, db)))
    tag = {(False, True): '改对', (True, False): '改错', (True, True): '都对', (False, False): '都错'}[ob, ox]
    d = '+'.join(sorted(O.diff(O.comp(b), O.comp(x)) or {'SAME'})); cnt[tag] += 1; kinds[tag, d] += 1
    if tag in ('改对', '改错'): print(f'[{tag}:{d}] {db} | {B[k]["question"]}\n   gold: {g}\n   基线: {b}\n   两阶段: {x}')
print(dict(cnt)); print('成分变化:', dict(kinds.most_common(12)))
