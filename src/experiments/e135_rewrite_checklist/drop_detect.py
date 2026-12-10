#!/usr/bin/env python3
"""Q2:不拆 SQL、只看问句语义,能否检出"改写丢限定"?
判据:上一轮自足问句里的实词,在本轮自足问句与本轮原问句里都没出现 ⇒ 疑似丢限定。先算基率/开火率/精度(J5)。"""
import json, re
from collections import defaultdict, Counter
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
STOP = set('a an the of in on at for to and or is are was were do does did what which who whom whose how many much '
           'me show list give tell all their there them these those it its this that from by with as are be been being '
           'please also only just now then each every any some more most least less than not no'.split())
def words(s):
    return {w for w in re.findall(r"[a-z0-9_']+", (s or '').lower()) if w not in STOP and len(w) > 2}
RUNS = [('B 链式+上轮SQL', 'e132b_chainrw_prevsql'), ('C B+示例', 'e133c_chainrw_demos'), ('D B+清单', 'e135a_chainrw_checklist')]
TR = {}
for nm, run in RUNS:
    d = defaultdict(dict)
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); d[str(t['dialog_id'])][t['turn_id']] = t
    TR[run] = d
def sc(run, t):
    r = TR[run][str(R[t]['dialog_id'])].get(R[t]['turn_id'])
    m = re.search(r'(?im)^\s*SELF-CONTAINED\s*:\s*(.+)$', (r or {}).get('response', '') or '')
    return m.group(1).strip() if m else ''
print(f'{"路线":<18}{"开火率":>9}{"开火时正确":>11}{"未开火时正确":>13}{"差":>8}{"开火轮数":>9}')
for nm, run in RUNS:
    fire = nof = fc = nc = 0
    for t in range(N):
        if R[t]['turn_id'] == 0: continue
        prev, cur, q = sc(run, t - 1), sc(run, t), R[t]['question']
        if not prev or not cur: continue
        dropped = words(prev) - words(cur) - words(q)
        if dropped: fire += 1; fc += ts(run, t)
        else: nof += 1; nc += ts(run, t)
    print(f'{nm:<20}{100*fire/(fire+nof):>8.1f}%{100*fc/max(fire,1):>10.1f}%{100*nc/max(nof,1):>12.1f}%'
          f'{100*fc/max(fire,1)-100*nc/max(nof,1):>+8.1f}{fire:>9}')
print('\n按丢掉的实词个数分层(B 链式+上轮SQL):')
run = 'e132b_chainrw_prevsql'; by = defaultdict(lambda: [0, 0])
for t in range(N):
    if R[t]['turn_id'] == 0: continue
    prev, cur, q = sc(run, t - 1), sc(run, t), R[t]['question']
    if not prev or not cur: continue
    n = len(words(prev) - words(cur) - words(q)); k = min(n, 3)
    by[k][0] += ts(run, t); by[k][1] += 1
for k in sorted(by):
    c, n = by[k]; print(f'  丢 {k}{"+" if k==3 else ""} 个实词:{n:>4} 轮,正确率 {100*c/n:5.1f}%')
