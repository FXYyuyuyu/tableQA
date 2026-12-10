#!/usr/bin/env python3
"""e117 池组合重选(只动池子,选择层 = 收空版;门槛与流程见 PREREG.md)。
候选 = 缓存 8 条 + 新路线(e117a 链接前置·只剪枝、e117b 编辑式)+ e115b(首轮池版 e055)。
穷举规模 4–8 的全部子集;交叉验证**按数据库分折**(5 折);另报全量最优(乐观值)。"""
import json, os, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
E112 = '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e112_single_decision'
sys.path.insert(0, E112)
import ev as E

EXTRA = json.load(open(os.path.join(HERE, 'extra_channels.json'), encoding='utf-8'))  # 由 chan_eval 产出
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
NAMES = [c['name'] for c in R[0]['cands']] + list(EXTRA)
NOTHINK = {'e005_full_qwen', 'e007_mult_qwen', 'e117b_edit'}          # 不展开推理的通道


def sig_job(a):
    sql, db = a
    e = E.executor.run(sql or '', db)
    if e.status != 'ok': return a, None
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, ((rows, len(cols)) if rows else ((), cols), cols)


# 逐轮 × 逐候选:SQL / 执行签名 / 列名 / 形式分 / 是否判对
SQ = [[c['sql'] or '' for c in r['cands']] + [EXTRA[n]['sql'].get(str(t), '') for n in EXTRA] for t, r in enumerate(R)]
TS = [[bool(c['ts']) for c in r['cands']] + [bool(EXTRA[n]['ts'].get(str(t), False)) for n in EXTRA]
      for t, r in enumerate(R)]
jobs = sorted({(SQ[t][i], R[t]['db_id']) for t in range(N) for i in range(len(NAMES))})
with ProcessPoolExecutor(max_workers=20) as ex:
    EX = dict(ex.map(sig_job, jobs, chunksize=64))
SIG = [[(EX[(SQ[t][i], R[t]['db_id'])] or (None, None))[0] for i in range(len(NAMES))] for t in range(N)]
COL = [[(EX[(SQ[t][i], R[t]['db_id'])] or (None, None))[1] for i in range(len(NAMES))] for t in range(N)]
FRM = [[float(E.SIGN @ E.form(SQ[t][i])) for i in range(len(NAMES))] for t in range(N)]
DB = [R[t]['db_id'] for t in range(N)]
print(f'候选 {len(NAMES)} 条:' + ', '.join(f'{n}({100*sum(TS[t][i] for t in range(N))/N:.2f})' for i, n in enumerate(NAMES)), flush=True)


def pick(t, sub):
    g = defaultdict(list)
    for i in sub:
        if SIG[t][i] is not None: g[SIG[t][i]].append(i)
    if not g: return sub[0]
    s = max(g, key=lambda s: (len(g[s]), -min(g[s]))); mem = g[s]
    if len(mem) < 2: return min(mem)
    lv = [i for i in mem if COL[t][i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[t][i] for i in lv); top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[t][i] == top]
    else: lv = mem
    return max(lv, key=lambda i: (FRM[t][i], -i))


def score(sub, turns):
    return 100 * sum(TS[t][pick(t, sub)] for t in turns) / len(turns)


ALL = list(range(len(NAMES)))
SUBS = [s for k in range(4, 9) for s in itertools.combinations(ALL, k)]
print(f'子集总数 {len(SUBS)}', flush=True)
dbs = sorted(set(DB))
folds = [[d for j, d in enumerate(dbs) if j % 5 == f] for f in range(5)]
TIDX = {d: [t for t in range(N) if DB[t] == d] for d in dbs}
FT = [sum((TIDX[d] for d in f), []) for f in folds]
cur = tuple(range(8))
print(f'现役 8 候选(收空版)全量 {score(cur, list(range(N))):.2f}', flush=True)

full = {s: score(s, list(range(N))) for s in SUBS}
best_full = max(full, key=full.get)
cv_pick, cv_hold = [], []
for f in range(5):
    tr = sum((FT[g] for g in range(5) if g != f), []); ho = FT[f]
    b = max(SUBS, key=lambda s: score(s, tr))
    cv_pick.append(b); cv_hold.append(score(b, ho))
cv_est = 100 * sum(sum(TS[t][pick(t, cv_pick[f])] for t in FT[f]) for f in range(5)) / N
base_cv = 100 * sum(sum(TS[t][pick(t, cur)] for t in FT[f]) for f in range(5)) / N
print(f'\n=== 交叉验证(按库 5 折)===')
for f in range(5):
    print(f'  折{f}: 选中 {[NAMES[i] for i in cv_pick[f]]}  留出折 {cv_hold[f]:.2f}')
print(f'  **CV 无偏估计 {cv_est:.2f}**(现役池同口径 {base_cv:.2f},Δ {cv_est-base_cv:+.2f})')
print(f'\n=== 全量最优(乐观值,仅参考)===\n  {[NAMES[i] for i in best_full]}  {full[best_full]:.2f}')
print('\n各规模最优(全量):')
for k in range(4, 9):
    b = max((s for s in SUBS if len(s) == k), key=full.get)
    nt = sum(1 for i in b if NAMES[i] in NOTHINK)
    print(f'  k={k}  {full[b]:.2f}  展开 {len(b)-nt} : 不展开 {nt}  {[NAMES[i] for i in b]}')
# 稳定入选率(全部折 + 全量前 20)
top = sorted(SUBS, key=full.get, reverse=True)[:20]
rate = Counter(i for s in top for i in s)
print('\n全量前 20 子集的入选率:' + ', '.join(f'{NAMES[i]} {100*rate[i]/20:.0f}%' for i in sorted(rate, key=lambda i: -rate[i])))
json.dump(dict(names=NAMES, cv_est=cv_est, base_cv=base_cv, cv_pick=[list(s) for s in cv_pick], cv_hold=cv_hold,
               best_full=list(best_full), best_full_score=full[best_full],
               per_k={k: [list(max((s for s in SUBS if len(s) == k), key=full.get)),
                          full[max((s for s in SUBS if len(s) == k), key=full.get)]] for k in range(4, 9)},
               sel_rate={NAMES[i]: rate[i] / 20 for i in rate}),
          open(os.path.join(HERE, 'pool_search.json'), 'w'), ensure_ascii=False, indent=1)
print('\n写出 pool_search.json')
