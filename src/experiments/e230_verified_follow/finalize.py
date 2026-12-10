#!/usr/bin/env python3
"""验证后经验库:V1 = 迁移检验 改对 > 改错 的规则;V0 = 改对 ≥ 改错 且至少一次改对。规则用修订版(若修订后才修好)。输出与 e226 同格式。"""
import json
from collections import defaultdict
E = 'src/experiments/e230_verified_follow'
ST = {json.loads(l)['id']: json.loads(l) for l in open(f'{E}/out/selftest.jsonl')}
RV = {json.loads(l)['id']: json.loads(l) for l in open(f'{E}/out/revise.jsonl')}
TF = defaultdict(lambda: [0, 0, 0])
for l in open(f'{E}/out/transfer.jsonl'):
    r = json.loads(l); s = TF[r['lesson']]; s[0] += 1; s[1] += (r['ok'] and not r['base']); s[2] += (r['base'] and not r['ok'])
B = {f'{x["key"][0]}|{x["key"][1]}': x for x in map(json.loads, open('src/experiments/e226_follow_reflect/bank_final.jsonl'))}
tot = [0, 0, 0]
for v, cond in (('V1', lambda s: s[1] > s[2]), ('V0', lambda s: s[1] >= s[2] and s[1] > 0)):
    n = 0
    with open(f'{E}/bank_{v}.jsonl', 'w', encoding='utf-8') as f:
        for i, s in TF.items():
            if not cond(s): continue
            x = dict(B[i]); x['rule'] = RV[i]['rule'] if (not ST[i]['ok'] and i in RV and RV[i]['ok']) else x['rule']
            f.write(json.dumps(x, ensure_ascii=False) + '\n'); n += 1
    print(v, n)
for s in TF.values(): tot = [a + b for a, b in zip(tot, s)]
print(f'迁移检验 {len(TF)} 条规则 {tot[0]} 次:改对 {tot[1]} / 改错 {tot[2]};规则级 改对>改错 {sum(s[1] > s[2] for s in TF.values())} / 改对<改错 {sum(s[1] < s[2] for s in TF.values())} / 持平 {sum(s[1] == s[2] for s in TF.values())}')
