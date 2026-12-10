#!/usr/bin/env python3
"""两半独立运行合并:runner 把子集 dialog_id 重编号为 0..n-1 ⇒ 按 (库, 各轮问句序列) 映射回参照运行的编号，并按参照运行顺序写出。
用法:merge.py <参照运行> <输出运行> <半 1> <半 2> ...;配置取参照运行的 split / dataset,取半 1 的其余字段，去掉 dialog_ids。"""
import json, sys, os, re
from collections import defaultdict
ref, dst, halves = sys.argv[1], sys.argv[2], sys.argv[3:]


def dl(r):
    D = defaultdict(dict)
    for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl')): D[str(t['dialog_id'])][t['turn_id']] = t
    return D


key = lambda d: (next(iter(d.values()))['db_id'], tuple(d[k]['question'] for k in sorted(d)))
P = dl(ref); K = defaultdict(list)
for i, d in P.items(): K[key(d)].append(i)
out = {}
for h in halves:
    for d in dl(h).values():
        j = K[key(d)].pop(0)
        for tid, t in d.items(): t['dialog_id'] = j; out[(j, tid)] = t
order = [(str(t['dialog_id']), t['turn_id']) for t in map(json.loads, open(f'src/runs/{ref}/traces.jsonl'))]
assert set(out) == set(order), (len(out), len(order))
os.makedirs(f'src/runs/{dst}', exist_ok=True)
open(f'src/runs/{dst}/traces.jsonl', 'w').write(''.join(json.dumps(out[k], ensure_ascii=False) + '\n' for k in order))
cfg = open(f'src/runs/{halves[0]}/config.yaml').read()
cfg = re.sub(r'(?m)^run_name:.*$', f'run_name: {dst}', cfg); cfg = re.sub(r"(?m)^dialog_ids:.*$", "dialog_ids: ''", cfg)
open(f'src/runs/{dst}/config.yaml', 'w').write(cfg); print('合并', dst, len(order))
