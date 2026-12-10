#!/usr/bin/env python3
"""e081 step 6: the ONE evidence source the candidate-side audit cannot cover — the NEXT question.

Turn t+1 presupposes properties of turn t's answer ("of those, which is cheapest?" presupposes the
turn-t result carries a price column and is a set). That is information about turn t that exists
NOWHERE in turn t's own candidates. Tests whether next-question tokens separate the TS-correct
candidate from the picked-wrong one, on the A+B selection-layer classes.
"""
import json, os, re, sys
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
by = defaultdict(dict)
for r in R: by[r['dialog_id']][r['turn_id']] = r
STOP = set('the a an of in on for to is are what show me list all and or which how many'.split())

def toks(s): return {w for w in re.findall(r'[a-z]+', (s or '').lower()) if w not in STOP and len(w) > 2}

def cols_tabs(sql):
    s = (sql or '').lower()
    ids = set(re.findall(r'[a-z_][a-z0-9_]*', s))
    kw = set('select from where join on group by order limit having as and or not in like '
             'count sum avg min max distinct asc desc between is null left inner outer union '
             'intersect except t1 t2 t3 t4'.split())
    out = set()
    for i in ids - kw:
        out |= {p for p in i.split('_') if len(p) > 2}
    return out

def score(sql, nq):
    """overlap between the NEXT question's content words and this candidate's schema identifiers"""
    ct = cols_tabs(sql); nt = toks(nq)
    return len(ct & nt)

SEL = [r for r in R if r['oracle_ok'] and not r['pick_ok']]
win = lose = tievals = 0; nhas = 0
for r in SEL:
    d, ti = r['dialog_id'], r['turn_id']
    nxt = by[d].get(ti + 1)
    if not nxt: continue
    nq = nxt['question']; nhas += 1
    p = score(r['cands'][r['pick']]['sql'], nq)
    ci = [i for i in range(8) if r['cands'][i]['ts']]
    c = max(score(r['cands'][i]['sql'], nq) for i in ci)
    win += (c > p); lose += (c < p); tievals += (c == p)
print(f'=== 选择层中有后继轮的 {nhas} 轮:下一问句与候选 schema 标识符的重叠 ===')
print(f'  正确候选重叠更高 {win} ({100*win/max(nhas,1):.1f}%)')
print(f'  被选(错)候选更高 {lose} ({100*lose/max(nhas,1):.1f}%)')
print(f'  持平             {tievals} ({100*tievals/max(nhas,1):.1f}%)')
print(f'  => 净可判别信号 {win-lose} 轮 ({100*(win-lose)/max(nhas,1):+.1f}%),随机应为 0')

# same probe on ALL turns: does next-question overlap rank the correct candidate first?
tot = hit = 0
for r in R:
    d, ti = r['dialog_id'], r['turn_id']
    nxt = by[d].get(ti + 1)
    if not nxt or not r['oracle_ok']: continue
    nq = nxt['question']
    sc = [(score(c['sql'], nq), -i, i) for i, c in enumerate(r['cands'])]
    best = max(sc)[2]
    tot += 1; hit += r['cands'][best]['ts']
print(f'\n=== 全部有后继且 oracle 可达的 {tot} 轮:仅按"下一问句重叠"选 ===')
print(f'  命中率 {100*hit/max(tot,1):.2f}%  (作为独立选择器的强度)')
