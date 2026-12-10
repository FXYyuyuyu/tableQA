#!/usr/bin/env python3
"""e233 J5/J7:dev 追问轮(e215d 历史)上,转移示例结构重排前后:6 条示例中被替换的条数、示例上一轮 SQL 与本链上一轮 SQL 的结构形状一致度;并打印一例提示差异。"""
import json, os, re, sys, difflib
import numpy as np
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
import mtsql.gen.structured as S
T = {(t['dialog_id'], t['turn_id']): t for t in map(json.loads, open('src/runs/e215d_e055fp_lessonfirst/traces.jsonl'))}
def P(w):
    c = RunConfig.from_yaml('src/runs/e215d_e055fp_lessonfirst/config.yaml'); c.transition_struct = w; return make_prompter(c)
P0, P5, P10 = P(0.0), P(0.5), P(1.0)
def demos(txt): return re.findall(r'Previous SQL: (.+)', txt)
def inter(d, j):
    I = [{'utterance': T[(d, i)]['question'], 'query': re.sub(r'(?s)^.*</think>', '', T[(d, i)]['response']).strip()} for i in range(j)]
    return I + [{'utterance': T[(d, j)]['question']}]
st = {0.5: [], 1.0: []}; sim = {0: [], 0.5: [], 1.0: []}
for (d, j), t in list(T.items()):
    if j == 0: continue
    I = inter(d, j); ps = S._shape(t and T[(d, j - 1)]['pred_sql'])
    outs = {0: P0.build(t['db_id'], I)[-1]['content'], 0.5: P5.build(t['db_id'], I)[-1]['content'], 1.0: P10.build(t['db_id'], I)[-1]['content']}
    for w, o in outs.items():
        ds = demos(o)
        if ps: sim[w].append(np.mean([sum(a == b for a, b in zip(ps, S._shape(x) or ())) / len(ps) if S._shape(x) else 0 for x in ds]) if ds else 0)
        if w: st[w].append(len(set(demos(outs[0])) - set(ds)))
print(f'追问 {len(st[0.5])} 轮;6 条示例中被替换条数 平均 w=0.5 {np.mean(st[0.5]):.2f} / w=1.0 {np.mean(st[1.0]):.2f}')
print('示例上一轮 SQL 与本链上一轮 SQL 结构一致度 平均:' + ' / '.join(f'w={w} {np.mean(v):.3f}' for w, v in sim.items()))
d, j = '7', 1; I = inter(d, j)
a = P0.build(T[(d, j)]['db_id'], I)[-1]['content']; b = P5.build(T[(d, j)]['db_id'], I)[-1]['content']
print('\n'.join(list(difflib.unified_diff(a.split('\n'), b.split('\n'), lineterm='', n=0))[:30]))
