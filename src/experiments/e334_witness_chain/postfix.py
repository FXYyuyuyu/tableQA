#!/usr/bin/env python3
"""e334 步骤 5(零 GPU):witness 链专属输出解析修正 → e334t_witness_nl。
(1) 去掉结尾无 ORDER BY 的 LIMIT n(探查只见到一行 ⇒ 模型加 LIMIT 1,是看数据的副作用);(2) 输出不是 SQL 时取第二步文本中最后一个 SELECT 语句。"""
import json, re
src, dst = 'src/runs/e334t_witness/traces.jsonl', 'src/runs/e334t_witness_nl/traces.jsonl'
n1 = n2 = 0; out = []
for t in map(json.loads, open(src)):
    s = t['pred_sql'] or ''
    if not re.match(r'(?is)\s*(select|with)\b', s):
        m = re.findall(r'(?is)\bSELECT\b[^;\n]*?\bFROM\b[^;\n]*', (t['response'] or '').split('CHECK:')[-1])
        if m: s = m[-1].strip().rstrip('.'); n2 += 1
    if re.search(r'(?i)\blimit\s+\d+\s*;?\s*$', s) and not re.search(r'(?i)\border\s+by\b', s):
        s = re.sub(r'(?i)\s*\blimit\s+\d+\s*;?\s*$', '', s); n1 += 1
    t['pred_sql'] = s; out.append(json.dumps(t, ensure_ascii=False))
open(dst, 'w').write('\n'.join(out) + '\n'); print(f'去 LIMIT {n1},补取 SELECT {n2}')
