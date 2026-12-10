#!/usr/bin/env python3
"""e221 步骤 0d:(1) 追问库中依赖上下文的教训方向:错误 SQL 多沿用了上一轮成分(该改没改)vs 丢了上一轮成分(该留没留);
(2) gold 本身的继承率(train vs dev):追问轮 gold 保留上一轮 gold 的 WHERE 条件 / FROM 表 / 投影 的比例。"""
import json, os, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e221_follow_lesson']
from diag import comps, label_bank, prev_gold_map
from mtsql.data.loader import load_dialogues
B = label_bank('src/experiments/e216_first_bank/bank_follow.jsonl'); M = prev_gold_map()
D = Counter()
for x in B:
    if x['ctx'] != 'ctx': continue
    k = (x['key'][0], int(x['key'][1])); P, G, W = comps(M.get((k[0], k[1] - 1))), comps(x['gold']), comps(x['wrong'])
    for c in x['ctxc']:
        if c in ('SEL', 'FROM', 'WHERE', 'GROUP'):
            if (W[c] & P[c]) - G[c]: D[f'{c} 多沿用']+= 1
            if (G[c] & P[c]) - W[c]: D[f'{c} 丢了继承']+= 1
        else:
            D[f'{c} ' + ('多沿用' if P[c] == W[c] else '丢了继承')] += 1
print('## 追问库依赖上下文教训的方向:' + ' / '.join(f'{c} {v}' for c, v in sorted(D.items())))
for split in ('train', 'dev'):
    R = Counter(); n = Counter()
    for d in load_dialogues('sparc', split):
        it = d['interaction']
        for j in range(1, len(it)):
            P, G = comps(it[j - 1]['query']), comps(it[j]['query'])
            if not P or not G: continue
            for c in ('WHERE', 'FROM', 'SEL'):
                if P[c]:
                    n[c] += 1; R[c + ' 全保留'] += P[c] <= G[c]; R[c + ' 部分保留'] += bool(P[c] & G[c])
    print(f'## {split} gold 追问继承率:' + ' / '.join(f'{c}:全保留 {100*R[c+" 全保留"]/n[c]:.1f}% 部分 {100*R[c+" 部分保留"]/n[c]:.1f}%(n={n[c]})' for c in ('WHERE', 'FROM', 'SEL')))
