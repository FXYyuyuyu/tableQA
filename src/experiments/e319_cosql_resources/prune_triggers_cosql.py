#!/usr/bin/env python3
"""e319 CoSQL 追问触发短语(与 e177 j5_agg.py 末段同一规则):catalog_v2_cosql.json 的追问触发短语,
在 CoSQL train gold 上算"该短语出现时本轮确实新引入该成分"的精度,保留精度 ≥0.40 且出现 ≥10 次者 → triggers_cosql.json。零 GPU。"""
import json, os, re, sys
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path[:0] = [REPO, 'src', 'src/experiments/e176_op_first']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
from j5 import comps
X = 'src/experiments/e319_cosql_resources'
TOK = re.compile(r"[a-z]+(?:'[a-z]+)?")
cat = json.load(open(f'{X}/catalog_v2_cosql.json'))
D = load_dialogues('cosql', 'train'); hit = Counter(); good = Counter()
for dl in D:
    it = dl['interaction']
    for j in range(1, len(it)):
        g, gp = comps(it[j]['query']), comps(it[j - 1]['query'])
        if g is None or gp is None: continue
        ws = ' ' + ' '.join(TOK.findall(it[j]['utterance'].lower())) + ' '
        for c_ in cat['followup']:
            for ph in c_['cues']:
                if f' {ph} ' in ws:
                    hit[(c_['key'], ph)] += 1; good[(c_['key'], ph)] += c_['key'] in (g - gp)
keep = {}
for (key, ph), n in hit.items():
    p = good[(key, ph)] / n
    if p >= 0.4 and n >= 10: keep.setdefault(key, []).append((round(p, 2), ph))
for key, v in keep.items(): print(f'  {key:<18} ' + ', '.join(f'{ph}({p})' for p, ph in sorted(v, reverse=True)))
json.dump({k: [ph for _, ph in sorted(v, reverse=True)] for k, v in keep.items()}, open(f'{X}/triggers_cosql.json', 'w'), ensure_ascii=False, indent=1)
print(f'写出 triggers_cosql.json({sum(len(v) for v in keep.values())} 个短语,{len(keep)} 个成分)')
