#!/usr/bin/env python3
"""e265:用户 2026-07 的 Rose-SQL 完整复现(text2sql/runs/eacr_sparc_qwen3_8b_rose_ladder_b1–b4,Qwen3-8B,dev 1203 轮)按轮次 TS(同我们的 first_error.ts 判对)。"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from first_error import ts
B = '/data/fxy/workspace/text2sql/runs/eacr_sparc_qwen3_8b_rose_ladder_'
NAME = {'b1': 'B1 Role-State', 'b2': 'B2 +角色知识', 'b3': 'B3 +轨迹', 'b4': 'B4 +锚点'}
PAPER = {'b1': 65.37, 'b2': 65.75, 'b3': 70.00, 'b4': 72.73}
for b in ('b1', 'b2', 'b3', 'b4'):
    R = [json.loads(l) for l in open(B + b + '/dev_results.jsonl')]
    jobs = [(r['final_sql'] or '', r['gold_sql'], r['db_id']) for r in R]
    with ProcessPoolExecutor(20) as ex: ok = list(map(bool, ex.map(ts, jobs, chunksize=8)))
    acc = defaultdict(lambda: [0, 0])
    for r, o in zip(R, ok): a = acc[min(int(r['turn_id']), 3) + 1]; a[0] += o; a[1] += 1
    print(f'{NAME[b]:<16} 总 TS {100*sum(ok)/len(ok):.2f}(论文 {PAPER[b]})| ' + ' '.join(f'T{t} {100*a/n:.1f}' for t, (a, n) in sorted(acc.items())))
print('Rose 论文表 9(完整 Rose-SQL,8B):T1 82.9 T2 69.2 T3 64.1 T4 68.2;我们 8B 部署:T1 81.0 T2 73.9 T3 68.9 T4 70.5')
