#!/usr/bin/env python3
"""三个变体库:A 新首轮库全部(不过滤噪声);B 新首轮库剔除 NOISE=yes;C 新首轮库全部 + e212 混合库中的追问条目(组成同 e215 的混合库)。"""
import json
E = 'src/experiments/e229_first_reflect'
N = [json.loads(l) for l in open(f'{E}/bank_first_v2.jsonl', encoding='utf-8')]
N = [x for x in N if x.get('rule')]
def w(fn, L):
    with open(f'{E}/{fn}', 'w', encoding='utf-8') as f:
        for x in L: f.write(json.dumps(x, ensure_ascii=False) + '\n')
    print(fn, len(L))
w('bank_A.jsonl', [dict(x, noise='') for x in N])
w('bank_B.jsonl', [x for x in N if not x['noise'].lower().startswith('yes')])
old_follow = [json.loads(l) for l in open('src/experiments/e212_full_bank/bank_full.jsonl', encoding='utf-8')]
w('bank_C.jsonl', [dict(x, noise='') for x in N] + [x for x in old_follow if x['prev_q']])
