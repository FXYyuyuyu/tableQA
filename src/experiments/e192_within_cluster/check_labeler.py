import json, sys
from collections import Counter
fn = sys.argv[1]; c = Counter()
for l in open(fn, encoding='utf-8'):
    it = json.loads(l)
    if it['fz_ok'] is None: c['造库失败'] += 1; continue
    for x in it['texts']:
        c[(it['fz_ok'][x], it['ts_ok'][x])] += 1
    labs = {it['ts_ok'][x] for x in it['texts']}
    if len(labs) > 1:
        c['决定轮'] += 1; c['决定轮全一致'] += all(it['fz_ok'][x] == it['ts_ok'][x] for x in it['texts'])
        ok = [x for x in it['texts'] if it['ts_ok'][x]]; bad = [x for x in it['texts'] if not it['ts_ok'][x]]
        for a in ok:
            for b in bad:
                c['决定对'] += 1; c['方向对'] += it['fz_ok'][a] and not it['fz_ok'][b]; c['方向反'] += it['fz_ok'][b] and not it['fz_ok'][a]
n = sum(v for k, v in c.items() if isinstance(k, tuple))
print(f"{fn.split('/')[-1]}: 写法一致 {100*(c[(True,True)]+c[(False,False)])/n:.1f}%(fz对ts对 {c[(True,True)]} / fz对ts错 {c[(True,False)]} / fz错ts对 {c[(False,True)]} / fz错ts错 {c[(False,False)]});"
      f"决定轮 {c['决定轮']} 全一致 {c['决定轮全一致']};决定对 {c['决定对']}:方向对 {c['方向对']} / 反 {c['方向反']} / 不区分 {c['决定对']-c['方向对']-c['方向反']}")
