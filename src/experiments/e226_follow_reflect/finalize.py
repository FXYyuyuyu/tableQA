#!/usr/bin/env python3
"""给反思库加 AST 上下文标签(e221 bank_follow_labels.json:ctx / free / none / unk)→ bank_final.jsonl。"""
import json
L = {tuple(x['key']): x['ctx'] for x in json.load(open('src/experiments/e221_follow_lesson/bank_follow_labels.json'))}
n = 0
with open('src/experiments/e226_follow_reflect/bank_final.jsonl', 'w', encoding='utf-8') as f:
    for l in open('src/experiments/e226_follow_reflect/bank_follow_ctx.jsonl', encoding='utf-8'):
        x = json.loads(l); x['ctx_ast'] = L.get(tuple(x['key']), 'unk'); f.write(json.dumps(x, ensure_ascii=False) + '\n'); n += 1
print(n)
