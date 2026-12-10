#!/usr/bin/env python3
"""e333 步骤 2(只看 train):同簇代表错的轮，列出 现代表 vs 簇内 TS 对成员 的 SQL,看写法差异类别。"""
import sys
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e331_divergence_repair')
from diag import S, load, metr
nm = sys.argv[1] if len(sys.argv) > 1 else 'CoSQL train'
T = load(nm); B = [S.select(t, prune=False, use_route=False) for t in T]
for t, b in zip(T, B):
    if b['ok']: continue
    e = S.exq(b['sql'], t['db'])
    if not e: continue
    mem = [c for c in t['cands'] if (S.exq(c['sql'], t['db']) or {}).get('sig') == e['sig']]
    good = [c for c in mem if c['ok']]
    if not good: continue
    print(f"### {t['did']}/{t['tid']} {t['db']} 簇 {len(mem)} 对 {len(good)} | Q: {t['q'][:150]}")
    print(f"  GOLD {t['gold']}")
    print(f"  REP[{b['slot']}] {b['sql']}")
    seen = set()
    for c in good:
        if c['sql'] in seen: continue
        seen.add(c['sql']); print(f"  OK[{c['slot']}] {c['sql']}")
    bad = {c['sql'] for c in mem if not c['ok']} - {b['sql']}
    for s in list(bad)[:2]: print(f"  BAD {s}")
