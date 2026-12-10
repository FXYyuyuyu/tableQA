#!/usr/bin/env python3
"""e284 诊断:目标轮上模型是否照示例写出了 gold 的难点结构(集合运算 / 嵌套 / 分组),以及结构对了时错在哪(成分差)。"""
import json, os, sys
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e284_oracle_hard'), os.path.join(REPO, 'src/experiments/e248_ops_check')]
sys.argv = sys.argv[:1] + ['train']
from build_oracle import feat, comps   # noqa(导入时会重建示例表,内容不变)
L = lambda r: {f"{t['dialog_id']}|{t['turn_id']}": t for t in map(json.loads, open(os.path.join(REPO, f'src/runs/{r}/traces.jsonl')))}
E = os.path.join(REPO, 'src/experiments/e284_oracle_hard')
tg = json.load(open(f'{E}/targets.json')); R = {v: L(f'e284_{v}') for v in ('base', 'A', 'B')}
for v in ('base', 'B', 'A'):
    c = Counter()
    for k in tg:
        t = R[v][k]; gf, pf = feat(t['gold']), feat(t['pred_sql'])
        c['结构与 gold 相同'] += gf == pf
        if gf == pf:
            d = comps(t['gold'], t['pred_sql'] or '')
            c['结构同·只差投影' if d <= {'S', 'A'} else '结构同·其他成分差'] += 1
    print(f'{v}:目标 {len(tg)} 轮 ' + ', '.join(f'{x} {y}' for x, y in c.items()))
