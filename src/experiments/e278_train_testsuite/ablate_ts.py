#!/usr/bin/env python3
"""e278:e273 部署栈组件对照在 train 上改用自造测试库口径重判,对照 dev 官方测试库口径 —— 看以前"train 正 / dev 负"的反转是否由判对口径造成。"""
import json, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, 'src/experiments/e273_select_train')
import sel as S
TS = json.load(open('src/experiments/e278_train_testsuite/ts_labels_train.json'))
TR = S.prepare('train')
TRts = json.loads(json.dumps(TR))
for t in TRts:
    for c in t['cands']: c['ok'] = bool(c['sql']) and bool(TS.get('\x1f'.join((c['sql'], t['gold'], t['db'])), 0))
DEV = S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')
TT = {'train(原库口径)': TR, 'train(测试库口径)': TRts, 'dev(官方测试库)': DEV}


def run(T, **kw): return [S.select(t, **kw) for t in T]


def im(T, ch):
    D = defaultdict(list)
    for t, c in zip(T, ch): D[t['did']].append(c['ok'])
    return 100 * sum(all(v) for v in D.values()) / len(D)


REL = [sum(t['cands'][i]['ok'] for t in TR) / len(TR) for i in range(8)]
rank = {s: r for r, s in enumerate(sorted(range(8), key=lambda i: -REL[i]))}
def rep_rel(cands, db): return min(cands, key=lambda c: rank[c['slot']])
def rep_textmaj(cands, db):
    n = Counter(' '.join(c['sql'].lower().split()) for c in cands)
    return max(cands, key=lambda c: (n[' '.join(c['sql'].lower().split())], float(S.SIGN @ S.form(c['sql'])), -c['slot']))
def key_rel(t, g, cands, s): return (len(g[s]), -min(rank[cands[j]['slot']] for j in g[s]))
VAR = {'剪枝关': dict(prune=False), '空结果回退关': dict(fb=False), '代表=槽号最小': dict(rep_mode='slot'),
       '代表=train 可靠度最高链': dict(rep_mode=rep_rel), '代表=簇内 SQL 文本多数': dict(rep_mode=rep_textmaj), '平票破平=train 可靠度': dict(cluster_key=key_rel)}
for nm, T in TT.items():
    b = run(T); print(f'{nm:<18} 基线 QM {100*sum(c["ok"] for c in b)/len(T):.2f} 整段 {im(T, b):.2f}')
for nm, kw in VAR.items():
    line = f'{nm:<22}'
    for sp, T in TT.items():
        b = run(T); v = run(T, **kw)
        w = sum(y['ok'] and not x['ok'] for x, y in zip(b, v)); l = sum(x['ok'] and not y['ok'] for x, y in zip(b, v))
        line += f' | {sp} {100*(sum(c["ok"] for c in v)-sum(c["ok"] for c in b))/len(T):+.2f} ({w}/{l})'
    print(line, flush=True)
