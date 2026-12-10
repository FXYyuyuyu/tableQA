#!/usr/bin/env python3
"""e273:(1) 两划分"正确候选在哪一步丢掉"(全部答错轮 / 只错一轮的对话);(2) 部署栈组件对照(train 定、dev 参照):QM、整段全对、对现役赢/输。"""
import json, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, 'src/experiments/e273_select_train')
import sel as S
TT = {'train': S.prepare('train'), 'dev': S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')}


def run(T, **kw): return [S.select(t, **kw) for t in T]


def im(T, ch):
    D = defaultdict(list)
    for t, c in zip(T, ch): D[t['did']].append(c['ok'])
    return 100 * sum(all(v) for v in D.values()) / len(D)


def locate(t):
    info = {}; c = S.select(t, info=info)
    if c['ok']: return None
    cands = [dict(x) for x in t['cands']]
    if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
    okj = [j for j, x in enumerate(cands) if x['ok']]
    if not okj: return '池无正解'
    G = info['groups']; cg = {gi for gi, mem in G.items() if set(mem) & set(okj)}
    if info['win'] in cg: return '空结果回退:代表挑错' if info.get('fb') else '簇内:代表挑错'
    if set(info['pruned']) & cg: return '正确簇被剪枝'
    if info.get('fb'): return '空结果回退改变分组'
    bc = max(len(G[g]) for g in cg); wn = len(G[info['win']])
    if bc == wn: return '平票:按槽号输'
    if bc > wn: return '正确簇票更多却输'
    return f'正确簇少 {min(wn - bc, 3)}{"+" if wn - bc >= 3 else ""} 票'


for sp, T in TT.items():
    base = run(T); D = defaultdict(list)
    for t, c in zip(T, base): D[t['did']].append((t, c['ok']))
    one = {d for d, v in D.items() if sum(not o for _, o in v) == 1}
    L = Counter(); L1 = Counter()
    for t, c in zip(T, base):
        if c['ok']: continue
        r = locate(t); L[r] += 1
        if t['did'] in one: L1[r] += 1
    print(f'== {sp}:复刻 QM {100*sum(c["ok"] for c in base)/len(T):.2f} 整段 {im(T, base):.2f};只错一轮 {len(one)} 段')
    for k, v in L.most_common(): print(f'   {k}: 全部 {v} / 只错一轮 {L1[k]}')
# 组件对照
REL = {}
for sp, T in TT.items(): REL[sp] = [sum(t['cands'][i]['ok'] for t in T) / len(T) for i in range(8)]
order_tr = sorted(range(8), key=lambda i: -REL['train'][i])   # train 单链可靠度名次(两划分都用 train 的)
rank = {s: r for r, s in enumerate(order_tr)}
print('train 单链可靠度名次(槽):', order_tr, ' 准确率', [round(100 * REL['train'][i], 1) for i in order_tr])


def rep_rel(cands, db): return min(cands, key=lambda c: rank[c['slot']])


def rep_textmaj(cands, db):
    n = Counter(' '.join(c['sql'].lower().split()) for c in cands)
    return max(cands, key=lambda c: (n[' '.join(c['sql'].lower().split())], float(S.SIGN @ S.form(c['sql'])), -c['slot']))


def key_rel(t, g, cands, s): return (len(g[s]), -min(rank[cands[j]['slot']] for j in g[s]))


VAR = {'剪枝关': dict(prune=False), '空结果回退关': dict(fb=False), '代表=槽号最小': dict(rep_mode='slot'),
       '代表=train 可靠度最高链': dict(rep_mode=rep_rel), '代表=簇内 SQL 文本多数': dict(rep_mode=rep_textmaj),
       '平票破平=train 可靠度': dict(cluster_key=key_rel)}
for i, r in enumerate(S.RULES): VAR[f'去规则{i} {r[2]}→{r[3]}'] = dict(rules=[x for j, x in enumerate(S.RULES) if j != i])
for nm, kw in VAR.items():
    line = f'{nm:<28}'
    for sp, T in TT.items():
        b = run(T); v = run(T, **kw)
        w = sum(y['ok'] and not x['ok'] for x, y in zip(b, v)); l = sum(x['ok'] and not y['ok'] for x, y in zip(b, v))
        line += f' | {sp} QM {100*sum(c["ok"] for c in v)/len(T)-100*sum(c["ok"] for c in b)/len(T):+.2f} 整段 {im(T, v)-im(T, b):+.2f} 赢/输 {w}/{l}'
    print(line, flush=True)
