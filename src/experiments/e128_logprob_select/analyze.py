#!/usr/bin/env python3
"""e128 分析:token 概率能否区分同一轮中的对/错候选(dev,描述性;任何规则须在 train 上标定)。"""
import json, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src'); sys.path.insert(0, '.'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths; bootstrap_paths()
import ev as E
D = 'src/experiments/e128_logprob_select'
SC = json.load(open(f'{D}/scores.json')); PICK = json.load(open(f'{D}/picks.json'))
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
POOLS = {
 'cur': ['e115c_e055_local', 'e115g_e054_local', 'e115h_e056_local', 'e115i_e057_local', 'e121c_e005_local', 'e121d_e007_local', 'e121b_e020_local', 'e121e_nl_local'],
 'e127': ['e115b_first_pool_form', 'e118a_plan2', 'e117b_edit', 'e120_e057_fp_embed', 'e121c_e005_local', 'e121d_e007_local', 'e118b_rewrite', 'e118d_compedit'],
}
LBL = {'cur': '现役 8 条', 'e127': '重组池 e127'}
sql = lambda k, t: CH[k]['sql'].get(str(t), '') or ''
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
KEYS = sorted({k for v in POOLS.values() for k in v})
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, None
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, ((rows, len(cols)) if rows else ((), cols))
jobs = sorted({(sql(k, t), R[t]['db_id']) for k in KEYS for t in range(N)})
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, jobs, chunksize=64))
SIG = lambda k, t: EXE[(sql(k, t), R[t]['db_id'])]
def auc(pos, neg):
    if not pos or not neg: return None, 0
    w = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg); return w, len(pos) * len(neg)
for p, pool in POOLS.items():
    print(f'\n################ {LBL[p]}')
    S = lambda k, t: SC.get(f'{p}|{t}|{k}')
    cov = sum(1 for t in range(N) for k in pool if sql(k, t).strip() and S(k, t) is not None) / sum(1 for t in range(N) for k in pool if sql(k, t).strip())
    print(f'  打分覆盖 {100*cov:.1f}%')
    A = defaultdict(lambda: [0, 0]); n_cont = 0
    sel = Counter(); fire = Counter(); nfire = 0
    for t in range(N):
        g = defaultdict(list)
        for k in pool:
            if SIG(k, t) is not None and S(k, t) is not None: g[SIG(k, t)].append(k)
        if not g: continue
        cl = [(s, mem) for s, mem in g.items()]
        ok = {s: ts(mem[0], t) for s, mem in cl}
        votes = {s: len(mem) for s, mem in cl}
        mean_ = {s: max(S(k, t)[1] for k in mem) for s, mem in cl}
        sum_ = {s: max(S(k, t)[0] for k in mem) for s, mem in cl}
        order = {s: min(pool.index(k) for k in mem) for s, mem in cl}
        # 选择
        v_top = max(cl, key=lambda x: (votes[x[0]], -order[x[0]]))[0]
        sel['数票'] += ok[v_top]
        sel['只看平均对数概率'] += ok[max(cl, key=lambda x: mean_[x[0]])[0]]
        sel['只看总对数概率'] += ok[max(cl, key=lambda x: sum_[x[0]])[0]]
        sel['数票,平票用平均对数概率'] += ok[max(cl, key=lambda x: (votes[x[0]], mean_[x[0]]))[0]]
        if votes[v_top] <= 3:
            nfire += 1
            fire['数票'] += ok[v_top]; fire['平均对数概率'] += ok[max(cl, key=lambda x: mean_[x[0]])[0]]
        # 区分度(只在有对有错的轮)
        pos = [s for s, _ in cl if ok[s]]; neg = [s for s, _ in cl if not ok[s]]
        if pos and neg:
            n_cont += 1
            for nm, f in (('平均对数概率', mean_), ('总对数概率', sum_), ('票数', votes)):
                w, n = auc([f[s] for s in pos], [f[s] for s in neg]); A[nm][0] += w; A[nm][1] += n
            # 票数相同的对/错簇之间,概率是否有区分力
            for s1 in pos:
                for s2 in neg:
                    if votes[s1] == votes[s2]:
                        A['同票时·平均对数概率'][0] += (mean_[s1] > mean_[s2]) + 0.5 * (mean_[s1] == mean_[s2]); A['同票时·平均对数概率'][1] += 1
    print(f'  有对有错的轮 {n_cont}(= 选择端真正要做判断的轮)')
    print('  区分度 AUC(对的簇排在错的簇前面的概率;0.5 = 随机):')
    for nm in ('票数', '平均对数概率', '总对数概率', '同票时·平均对数概率'):
        w, n = A[nm]; print(f'    {nm:<16} {w/n:.3f}  ({n} 对)')
    print('  全量选择准确率(收空前的纯数票口径):')
    for k in ('数票', '只看平均对数概率', '只看总对数概率', '数票,平票用平均对数概率'):
        print(f'    {k:<22} {100*sel[k]/N:6.2f}  (Δ {100*(sel[k]-sel["数票"])/N:+.2f})')
    print(f'  弱多数触发(胜出簇 ≤3 票):{nfire} 轮 = {100*nfire/N:.1f}%;盈亏线(数票在这些轮的正确率){100*fire["数票"]/nfire:.1f}%,改用概率 {100*fire["平均对数概率"]/nfire:.1f}%')
