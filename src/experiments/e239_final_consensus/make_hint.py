#!/usr/bin/env python3
"""把完整部署栈的最终预测(pred_*.sql,H1b 后)转成 dialog_id/turn_id/sql 的 jsonl,作为下一迭代的共识来源。用法:make_hint.py <pred.sql> <out.jsonl>"""
import json, sys, os
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e158_calibration_hints']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from collections import defaultdict
from h1_rule import rewrite as h1b
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
lines = [l.rstrip('\n') for l in open(sys.argv[1], encoding='utf-8')]; it = iter(lines); out = []
for i in range(max(by) + 1):
    if i > 0: next(it)
    for j in sorted(by.get(i, {})): out.append(next(it))
with open(sys.argv[2], 'w', encoding='utf-8') as f:
    for s, r in zip(out, R): f.write(json.dumps(dict(dialog_id=str(r['dialog_id']), turn_id=r['turn_id'], sql=h1b(s, r['question'], True) or s), ensure_ascii=False) + '\n')
print(len(out))
