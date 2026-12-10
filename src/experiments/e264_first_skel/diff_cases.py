#!/usr/bin/env python3
"""e264/e266:train 镜像首轮,两阶段相对基线 SQL 改变的轮 —— 改对 / 改错 / 仍错 的成分差与示例。用法:diff_cases.py <变体前缀> <链>"""
import json, os, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e248_ops_check']
V, C = sys.argv[1], sys.argv[2]; sys.argv = sys.argv[:1] + ['train']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import opdiff as O


def judge(s, g, db):
    import nodistinct as N
    from transform_probe import canon
    p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


F = lambda r: {str(t['dialog_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl')) if t['turn_id'] == 0}
B, X = F(f'e260t_base_{C}'), F(f'{V}_{C}')
cnt = Counter(); kinds = Counter()
for k in sorted(B, key=int):
    b, x = B[k]['pred_sql'] or '', X[k]['pred_sql'] or ''
    if b == x: continue
    g, db = B[k]['gold'], B[k]['db_id']; ob, ox = judge(b, g, db), judge(x, g, db)
    tag = {(False, True): '改对', (True, False): '改错', (True, True): '都对', (False, False): '都错'}[ob, ox]
    cnt[tag] += 1; kinds[tag, '+'.join(sorted(O.diff(O.comp(b), O.comp(x)) or {'SAME'}))] += 1
    if tag in ('改对', '改错'): print(f'[{tag}] {db} | {B[k]["question"]}\n   gold: {g}\n   基线: {b}\n   两阶段: {x}')
print(dict(cnt)); print('基线→两阶段 成分变化:', dict(kinds.most_common(12)))
