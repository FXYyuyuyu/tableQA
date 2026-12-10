#!/usr/bin/env python3
"""logprob 能不能把正确候选排到前面?—— 直接度量排序质量,而非加权后的端到端分数。

只在"同时含正解与错解、且该轮所有非空候选都有分数"的轮上比较,避免缺失偏差(另报缺失规模)。
  候选层:6 个候选按平均 token 对数概率排序
  答案层:按执行结果合并成不同答案后排序(答案分 = 簇内最高 logprob)
对照:随机(期望)、数票(现用规则)。另报相对数票的"救回 / 弄坏",以及门控切换的交叉验证。
"""
import json, os, sys
import numpy as np
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, HERE)
from diagnose import load, make_pick

NAMES, SIG, COL, FRM, TXT, TS, DLG = load(f'{HERE}/cache27.jsonl', sig_from_cache=False)
R = [json.loads(l) for l in open(f'{HERE}/cache27.jsonl', encoding='utf-8')]
CONF = {}
for l in open(f'{HERE}/conf_snapshot_77.jsonl', encoding='utf-8'):
    r = json.loads(l); CONF[(r['dialog_id'], r['turn_id'])] = r['conf']
NT, NC = TS.shape
LP = np.full((NT, NC), -np.inf)
for t, r in enumerate(R):
    for i, x in enumerate(CONF.get((r['dialog_id'], r['turn_id'])) or []):
        if isinstance(x, dict) and 'mean' in x:
            LP[t, i] = x['mean']
pick = make_pick(SIG, COL, FRM)
ALL = list(range(NC))


def complete(t):
    return all(np.isfinite(LP[t, i]) for i in ALL if (R[t]['cands'][i]['sql'] or '').strip())


def groups(t, with_err=False):
    g = defaultdict(list)
    for i in ALL:
        if SIG[t][i] is not None:
            g[SIG[t][i]].append(i)
        elif with_err:
            g[('ERR', i)].append(i)
    return g


mixed = [t for t in range(NT) if TS[t].any() and not TS[t].all()]
use = [t for t in mixed if complete(t)]
print(f'含正解与错解的轮 {len(mixed)};其中所有非空候选都有分数 {len(use)}({100*len(use)/len(mixed):.1f}%)')

cand, ans = defaultdict(float), defaultdict(float)
vote_fail = vote_ok = rescue = harm = 0
for t in use:
    ts, lp = TS[t], LP[t]
    v = pick(t, ALL)
    top = int(np.argmax(lp))
    order = np.argsort(-lp, kind='stable')
    cand['随机(期望)'] += ts.mean()
    cand['数票'] += ts[v]
    cand['logprob'] += ts[top]
    cand['MRR·logprob'] += 1.0 / (next(k for k, i in enumerate(order) if ts[i]) + 1)

    g = groups(t, with_err=True)
    keys = list(g)
    corr = {s: any(ts[i] for i in g[s]) for s in keys}
    size = {s: (len(g[s]) if s[0] != 'ERR' else 0) for s in keys}
    vo = sorted(keys, key=lambda s: (-size[s], min(g[s])))
    lo = sorted(keys, key=lambda s: -max(lp[i] for i in g[s]))
    ans['随机(期望)'] += np.mean([corr[s] for s in keys])
    ans['数票'] += corr[SIG[t][v]] if SIG[t][v] is not None else ts[v]
    ans['logprob'] += corr[lo[0]]
    ans['MRR·数票'] += 1.0 / (next(k for k, s in enumerate(vo) if corr[s]) + 1)
    ans['MRR·logprob'] += 1.0 / (next(k for k, s in enumerate(lo) if corr[s]) + 1)
    ans['答案数'] += len(keys)

    if not ts[v]:
        vote_fail += 1; rescue += ts[top]
    else:
        vote_ok += 1; harm += (not ts[top])

n = len(use)
print('\n=== 候选层:首位命中率(该轮排第一的候选是否正确)===')
for k in ('随机(期望)', '数票', 'logprob'):
    print(f'  {k:<12} {100*cand[k]/n:6.2f}%')
print(f'  MRR(第一个正确候选的倒数排名) logprob {cand["MRR·logprob"]/n:.3f}')

print(f'\n=== 答案层(按执行结果合并,平均 {ans["答案数"]/n:.2f} 个不同答案)===')
for k in ('随机(期望)', '数票', 'logprob'):
    print(f'  {k:<12} {100*ans[k]/n:6.2f}%')
print(f'  MRR  数票 {ans["MRR·数票"]/n:.3f}  |  logprob {ans["MRR·logprob"]/n:.3f}')

print('\n=== 相对数票:改用 logprob 首位会怎样 ===')
print(f'  数票选错的 {vote_fail} 轮里,logprob 首位正确(救回) {rescue} 轮 = {100*rescue/max(vote_fail,1):.1f}%')
print(f'  数票选对的 {vote_ok} 轮里,logprob 首位错误(弄坏) {harm} 轮 = {100*harm/max(vote_ok,1):.1f}%')
print(f'  净 {rescue-harm:+d} 轮')


# ---------- 门控切换:只在票数优势小、logprob 优势大时改用 logprob 首位答案 ----------
def switch_eval(m, d, turns):
    ok = []
    for t in turns:
        ts, lp = TS[t], LP[t]
        v = pick(t, ALL)
        g = groups(t)
        if len(g) < 2 or SIG[t][v] is None:
            ok.append(ts[v]); continue
        sizes = sorted((len(x) for x in g.values()), reverse=True)
        margin = sizes[0] - sizes[1]
        sv = SIG[t][v]
        bl = max(g, key=lambda s: max(lp[i] for i in g[s]))
        if bl == sv or margin > m:
            ok.append(ts[v]); continue
        gain = max(lp[i] for i in g[bl]) - max(lp[i] for i in g[sv])
        if not np.isfinite(gain) or gain < d:
            ok.append(ts[v]); continue
        ok.append(ts[max(g[bl], key=lambda i: lp[i])])
    return np.array(ok, bool)


ALLT = list(range(NT))
base = switch_eval(-1, 1e9, ALLT)
GRID = [(m, d) for m in (0, 1) for d in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5)]
print('\n=== 门控切换(票数优势 ≤ m 且 logprob 优势 ≥ δ 时改选)全量 1203 轮 ===')
print(f'  基准(数票) QM-TS {100*base.mean():.2f}')
for m, d in GRID:
    o = switch_eval(m, d, ALLT)
    w = int((o & ~base).sum()); l = int((~o & base).sum())
    print(f'  m={m} δ={d:<4} QM-TS {100*o.mean():6.2f}  Δ {100*(o.mean()-base.mean()):+5.2f}  赢/输 {w}/{l}')

folds = {f: [t for t in ALLT if DLG[t] % 2 == f] for f in (0, 1)}
gain_turns = 0
for f in (0, 1):
    tr, te = folds[f], folds[1 - f]
    best = max(GRID, key=lambda g: switch_eval(*g, tr).mean())
    o, b = switch_eval(*best, te), switch_eval(-1, 1e9, te)
    gain_turns += int(o.sum() - b.sum())
    print(f'  二折交叉:在折{f}上选 m={best[0]} δ={best[1]},折{1-f}上 Δ {100*(o.mean()-b.mean()):+.2f}')
print(f'  ★交叉验证合计 Δ {100*gain_turns/NT:+.2f}pp(净 {gain_turns:+d} 轮)')
