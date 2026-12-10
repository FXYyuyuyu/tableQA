#!/usr/bin/env python3
"""e335 edit 锚点版评估(train):单链按 gold 锚点类正确率 + 模型所选 ANCHOR 分布(对 gold 锚点轮的命中)。用法:edit_anc_eval.py <sparc|cosql> <运行...>"""
import os, sys, re, json
from collections import defaultdict, Counter
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
from slot_swap import S, labeled
import sqlglot
from sqlglot import exp
ds = sys.argv[1]
def feat(sql):
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return set()
    return {'T:' + t.name.lower() for t in a.find_all(exp.Table)} | {'C:' + c.name.lower() for c in a.find_all(exp.Column)}
J = lambda a, b: len(a & b) / max(1, len(a | b))
for r in sys.argv[2:]:
    T = labeled(ds, [r] * 8, 'e334_' + r)
    resp = {(str(t['dialog_id']), str(t['turn_id'])): t.get('response') or '' for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))}
    by = defaultdict(dict)
    for i, t in enumerate(T): by[str(t['did'])][int(t['tid'])] = i
    acc = defaultdict(list); hit = defaultdict(lambda: [0, 0]); first = []
    for d, m in by.items():
        for j in m:
            i = m[j]; ok = T[i]['cands'][0]['ok']
            if j == 0: first.append(ok); continue
            g = feat(T[i]['gold']); s = [J(g, feat(T[m[h]]['gold'])) for h in range(j) if h in m]
            if not s: continue
            mx = max(s); c = '无依赖' if mx < 0.2 else ('上一轮' if s[-1] >= mx - 1e-9 else '更早轮')
            acc[c].append(ok); acc['追问'].append(ok)
            a = re.search(r'(?im)^\s*ANCHOR\s*:\s*(\d+)', resp.get((d, str(j)), ''))
            if a and c != '无依赖':
                gt = max(range(len(s)), key=lambda h: (s[h], h)) + 1
                hit[c][0] += int(a.group(1)) == gt; hit[c][1] += 1
    n = len(T)
    print(f'{r:24s} 全部 {100 * sum(t["cands"][0]["ok"] for t in T) / n:.1f} 首轮 {100 * sum(first) / len(first):.1f} | ' +
          ' '.join(f'{c} {100 * sum(v) / len(v):.1f}(n={len(v)})' for c, v in acc.items()) +
          (' | ANCHOR 命中 gold 锚点轮:' + ', '.join(f'{c} {100 * a / max(1, b):.1f}%' for c, (a, b) in hit.items()) if hit else ''), flush=True)
