#!/usr/bin/env python3
"""e339:对比库二次过滤。① 投影子集不限列数(小方每列在大方都有值多重集相等的列,且逐行联合相等);② AST 五成分只有 OUTPUT 不同(换输出列 = 投影习惯,不是语义错);
③ 原因里 WRONG / CORRECT 大写字样改成自然说法。输出 contrast_bank_final.jsonl。"""
import os, sys, re, json
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e339_diverse_prompts', 'src/experiments/e335_flow_paradigms']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from build_contrast import run
from delta_parts import parts
D = 'src/experiments/e339_diverse_prompts'


def wide_cover(big, small):
    if big[1] < small[1] or len(big[0]) != len(small[0]) or not small[0]: return False
    cb = [Counter(str(r[i]) for r in big[0]) for i in range(big[1])]; pick = []
    for j in range(small[1]):
        cs = Counter(str(r[j]) for r in small[0]); m = [i for i in range(big[1]) if cb[i] == cs and i not in pick]
        if not m: return False
        pick.append(m[0])
    return Counter(tuple(str(r[i]) for i in pick) for r in big[0]) == Counter(tuple(map(str, r)) for r in small[0])


C = Counter(); O = open(f'{D}/contrast_bank_final.jsonl', 'w', encoding='utf-8')
for l in open(f'{D}/contrast_bank.jsonl', encoding='utf-8'):
    x = json.loads(l); w, g = run((x['wrong'], x['db']))[1], run((x['gold'], x['db']))[1]
    if w and g and (wide_cover(w, g) or wide_cover(g, w)): C['投影子集(多列)'] += 1; continue
    a, b = parts(x['wrong']), parts(x['gold'])
    if a and b and all(a[k] == b[k] for k in a if k != 'OUTPUT'): C['只有 OUTPUT 不同'] += 1; continue
    why = re.sub(r'\bthe WRONG query\b', 'this query', x['why'], flags=re.I); why = re.sub(r'\bWRONG query\b', 'query', why)
    why = re.sub(r'\bthe CORRECT query\b', 'the correct SQL', why, flags=re.I); why = why[0].upper() + why[1:]
    x['why'] = x['lesson'] = why; x['render'] = re.sub(r'(?m)(  Why it does not fit this question: ).*$', lambda m: m.group(1) + why, x['render'])
    C['保留'] += 1; C['保留首轮'] += not x['prev_q']; O.write(json.dumps(x, ensure_ascii=False) + '\n')
print('完成二次过滤', dict(C), flush=True)
