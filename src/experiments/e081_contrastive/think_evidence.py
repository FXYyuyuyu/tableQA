#!/usr/bin/env python3
"""e081 step 42: the REASONING TEXT as selection evidence - the one observable never used.

Every audit so far fed the selector the SQL, the execution result, and scalar summaries of the
generation (think LENGTH, latency). The `<think>` CONTENT itself - ~2600 characters per candidate in
which the model states what it believes the user is asking and why it picks those columns - was
never read. 6 of the 8 pool candidates carry it (e005/e007 are no-think by design).

Signals tested, all within-turn pairwise AUC (0.500 = no information):
  - think-space centrality: how typical is this candidate's reasoning among the others
  - hedging / self-correction markers ("wait", "actually", "alternatively", "not sure", ...)
  - how many distinct schema identifiers the reasoning considers (breadth of deliberation)
  - agreement between the reasoning's stated target columns and the SQL's actual projection
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
RUNS = {'e055_retr_k6': 0, 'e054_retrieval': 1, 'e056_retr_k8': 2, 'e057_retr_embed': 3,
        'e005_full_qwen': 4, 'e007_mult_qwen': 5, 'e020_think_iso_retrieval': 6,
        'e043_nlonly_clean': 7}
TH = defaultdict(dict)
for run, i in RUNS.items():
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if not l.strip(): continue
        t = json.loads(l)
        m = re.search(r'(?s)<think>(.*?)</think>', t.get('response') or '')
        TH[(str(t['dialog_id']), t['turn_id'])][i] = m.group(1) if m else ''
HAVE = [0, 1, 2, 3, 6, 7]                     # candidates that actually produce think

HEDGE = re.compile(r'\b(wait|actually|hmm|alternatively|however|but then|on second thought|'
                   r'not sure|unclear|ambiguous|might be|maybe|perhaps|could also|or should|'
                   r'reconsider|let me re|i think|probably)\b', re.I)
FLIP = re.compile(r'\b(wait|actually|but|however|instead|rather|no,|on second thought)\b', re.I)
KW = set('select from where join on group by order limit having as and or not in like count sum '
         'avg min max distinct asc desc between is null the a an of to for that this it is are '
         'we need should query table column user question answer sql'.split())


def toks(s):
    return {w for w in re.findall(r'[a-z_][a-z0-9_]{2,}', (s or '').lower()) if w not in KW}


def jac(a, b): return len(a & b)/max(len(a | b), 1) if (a or b) else 0.0


def stated_cols(th):
    """columns the reasoning says it will output"""
    out = set()
    for m in re.finditer(r'(?:select|output|return|need|want)s?\s+(?:the\s+)?([a-z_][a-z0-9_. ,]{2,60})',
                         (th or '').lower()):
        for w in re.split(r'[ ,.]+', m.group(1)):
            if len(w) > 2 and w not in KW: out.add(w)
    return out


def proj_cols(sql):
    m = re.search(r' select (.*?) from ', ' ' + re.sub(r'\s+', ' ', (sql or '').lower()) + ' ')
    if not m: return set()
    return {w for w in re.findall(r'[a-z_][a-z0-9_]{2,}', m.group(1)) if w not in KW}


SIG = {}
def s(n, f): SIG[n] = f
s('think中心性(与他候选平均Jaccard)', lambda c: c['_cen'])
s('think中心性(负)', lambda c: -c['_cen'])
s('犹豫词密度(负)', lambda c: -c['_hedge'])
s('犹豫词密度', lambda c: c['_hedge'])
s('自我翻转词密度(负)', lambda c: -c['_flip'])
s('考虑的标识符数量(负)', lambda c: -c['_nid'])
s('考虑的标识符数量', lambda c: c['_nid'])
s('think陈述列 vs SQL投影 一致', lambda c: c['_align'])
s('think长度(对照)', lambda c: c['_len'])

acc = {k: [0.0, 0] for k in SIG}
npair = 0
for r in R:
    k = (r['dialog_id'], r['turn_id'])
    th = TH.get(k, {})
    tk = {i: toks(th.get(i, '')) for i in HAVE}
    info = {}
    for i in HAVE:
        t = th.get(i, '')
        others = [j for j in HAVE if j != i and tk[j]]
        info[i] = {
            '_cen': (sum(jac(tk[i], tk[j]) for j in others)/max(len(others), 1)) if tk[i] else 0.0,
            '_hedge': len(HEDGE.findall(t))/max(len(t)/1000, 1e-9),
            '_flip': len(FLIP.findall(t))/max(len(t)/1000, 1e-9),
            '_nid': len(tk[i]),
            '_align': jac(stated_cols(t), proj_cols(r['cands'][i]['sql'])),
            '_len': len(t),
        }
    good = [i for i in HAVE if r['cands'][i]['ts'] and th.get(i)]
    bad = [i for i in HAVE if not r['cands'][i]['ts'] and r['cands'][i]['sql'] and th.get(i)]
    for a in good:
        for b in bad:
            npair += 1
            for nm, fn in SIG.items():
                va, vb = fn(info[a]), fn(info[b])
                acc[nm][0] += 1.0 if va > vb else (0.5 if va == vb else 0.0)
                acc[nm][1] += 1
print(f'=== think 内容作为判别信号:轮内配对 AUC ({npair} 对,仅 6 个有 think 的候选)===')
print(f'  {"信号":34s} {"AUC":>7s}')
for a, nm in sorted(((v[0]/max(v[1], 1), nm) for nm, v in acc.items()), key=lambda x: -abs(x[0]-0.5)):
    st = ' ***' if abs(a-0.5) > 0.05 else (' *' if abs(a-0.5) > 0.02 else '')
    print(f'  {nm:34s} {a:7.3f}{st}')
print(f'\n  【对照】此前测得最强信号 = 同签名候选数 0.725;全部可观测量组合 0.764')

# ---------- does think-space clustering differ from SQL-result clustering? ----------
print('\n=== think 空间的聚类 vs 执行签名聚类 ===')
agree = []
for r in R:
    k = (r['dialog_id'], r['turn_id']); th = TH.get(k, {})
    tk = {i: toks(th.get(i, '')) for i in HAVE if th.get(i)}
    ks = [i for i in HAVE if i in tk]
    if len(ks) < 2: continue
    same_sig = same_th = both = 0
    for a, b in itertools.combinations(ks, 2):
        ss = (r['cands'][a]['sig'] is not None and r['cands'][a]['sig'] == r['cands'][b]['sig'])
        st_ = jac(tk[a], tk[b]) > 0.5
        same_sig += ss; same_th += st_; both += (ss and st_)
    agree.append((same_sig, same_th, both, len(ks)*(len(ks)-1)//2))
A = np.array(agree)
print(f'  候选对中: 同执行签名 {100*A[:,0].sum()/A[:,3].sum():.1f}%  '
      f'think高度相似(Jaccard>0.5) {100*A[:,1].sum()/A[:,3].sum():.1f}%  '
      f'两者都满足 {100*A[:,2].sum()/A[:,3].sum():.1f}%')
print('  ⇒ 若 think 相似度与执行签名高度重合,则它不提供新的分组信息')
