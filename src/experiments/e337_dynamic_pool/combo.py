#!/usr/bin/env python3
"""e337 第二部分:7 链搭配搜索。候选库 lib_<ds>_<sp>.pkl(load_lib.py)。
投票代理 = 按执行签名分簇、最大簇胜、平票取优先级高者(优先级 = 设计集单链正确率),簇代表 = 簇内优先级最高者;最终用复刻栈 S.select 核对。
搭配准则(都在"设计集"上构造 7 链,在"评估集"上评):
  C0 现役 7 链 | C1 单链最强 7 条 | C2 贪心最大覆盖 pass@7 | C3 贪心最小平均两两同错率 P(都错)
  C4 贪心最小平均两两"错同答"率 P(都错且执行结果相同) | C5 贪心最大投票正确率(直接目标) | C6 C5 + 同簇 ≤1 条同族
协议:(a) 全集样本内(= 回答"现役是不是最优");(b) 按数据库二折交叉 × 10 次(设计/评估库不相交)。
另:随机 7 链组合上,投票正确率与平均单链 / 同错率 / 错同答率的相关,用来说明"该优化什么"。
用法:combo.py <sparc|cosql> <train|dev>"""
import os, sys, pickle, random, itertools
import numpy as np
from collections import defaultdict
ds, sp = sys.argv[1], sys.argv[2]
L = pickle.load(open(f'src/experiments/e337_dynamic_pool/lib_{ds}_{sp}.pkl', 'rb'))
import json
CFG = json.load(open('src/experiments/e337_dynamic_pool/run_scan.json'))


def leak(r):
    """用到 gold / oracle / 池输出的运行不可部署,剔除。"""
    c = CFG.get(r, {}).get('cfg', {})
    import re
    if re.match(r'^e316c?scy?_s\d$', r): return True   # 槽 0 配置的温度重采样(SC@8 样本):同配置换种子,不是搭配选择
    return (any(s in r.lower() for s in ('oracle', 'gold')) or c.get('history_source') == 'gold' or c.get('schema_prune') == 'oracle'
            or any(c.get(k) for k in ('oracle_demos', 'oracle_op_hint', 'same_db_oracle', 'prev_shape_source', 'prev_hint_pool', 'opfirst_gate_pool')))


keep = [k for k, r in enumerate(L['runs']) if not leak(r)]
print(f'  剔除泄漏运行 {len(L["runs"]) - len(keep)} 条:{[r for r in L["runs"] if leak(r)]}', flush=True)
L = {**L, 'runs': [L['runs'][k] for k in keep], 'ok': [L['ok'][k] for k in keep], 'sig': [L['sig'][k] for k in keep]}
R = L['runs']; OK = np.array(L['ok'], bool); K, N = OK.shape
ids = {}
SID = np.array([[(-1 if s is None else ids.setdefault((i, s), len(ids))) for i, s in enumerate(row)] for row in L['sig']], np.int64)
META = L['meta']; DID = np.array([hash(m[0]) for m in META]); DB = [m[2] for m in META]
DEP = list(range(7))   # load_lib 把现役 7 链放在最前
assert all(r in R for r in R[:7])
print(f'##### {ds} {sp}:候选库 {K} 条 × {N} 轮;现役 7 链 = {R[:7]}', flush=True)


def vote(sub, I, prio):
    """sub:链下标列表;I:轮下标数组;prio:每条链的优先级(越大越优)。返回每轮是否答对(代理)。"""
    sub = sorted(sub, key=lambda k: -prio[k]); S_ = SID[np.ix_(sub, I)]; O = OK[np.ix_(sub, I)]
    valid = S_ >= 0
    cnt = ((S_[:, None, :] == S_[None, :, :]) & valid[:, None, :] & valid[None, :, :]).sum(1)   # 每条链所在簇大小
    cnt = np.where(valid, cnt, 0)
    k = len(sub); score = cnt * (k + 1) + (k - np.arange(k))[:, None]   # 簇大 → 优先级高
    win = score.argmax(0)
    return O[win, np.arange(len(I))]


def im(okv, I):
    G = defaultdict(lambda: True)
    for o, i in zip(okv, I): G[DID[i]] &= bool(o)
    return 100 * np.mean(list(G.values()))


def pair_stats(I):
    W = ~OK[:, I]; S_ = SID[:, I]
    both = (W[:, None, :] & W[None, :, :]).mean(2)                                   # P(都错)
    same = (W[:, None, :] & W[None, :, :] & (S_[:, None, :] == S_[None, :, :]) & (S_[:, None, :] >= 0)).mean(2)   # P(都错且同答)
    return both, same


def build(I, crit, prio, both, same, pool):
    acc = OK[:, I].mean(1)
    if crit == 'C0': return DEP
    if crit == 'C1': return sorted(pool, key=lambda k: -acc[k])[:7]
    if crit in ('C6', 'C7'):
        S_ = SID[:, I]; AG = ((S_[:, None, :] == S_[None, :, :]) & (S_[:, None, :] >= 0)).mean(2)
        if crit == 'C7':   # 现役 7 个家族:每条库链归到最相似的现役链,家族内取设计集单链最强
            fam = {k: DEP[int(np.argmax(AG[k, DEP]))] for k in pool}
            return [max([k for k in pool if fam[k] == d], key=lambda k: acc[k]) for d in DEP]
        from scipy.cluster.hierarchy import linkage, fcluster
        from scipy.spatial.distance import squareform
        D_ = 1 - AG; np.fill_diagonal(D_, 0)
        lab = fcluster(linkage(squareform(D_, checks=False), 'average'), 15, 'maxclust')
        reps = [max([k for k in pool if lab[k] == c], key=lambda k: acc[k]) for c in set(lab)]
        sub = [max(reps, key=lambda k: acc[k])]
        while len(sub) < 7 and len(sub) < len(reps):
            sub.append(max([k for k in reps if k not in sub], key=lambda k: vote(sub + [k], I, prio).mean()))
        return sub
    if crit == 'C8':   # 从现役出发局部换槽:每次接受设计集投票提升 ≥ 0.25pp 的最佳单槽替换,最多 3 次
        sub = list(DEP); cur = vote(sub, I, prio).mean()
        for _ in range(3):
            best = (cur + 0.0025, None)
            for j in range(7):
                for k in pool:
                    if k in sub: continue
                    t = sub[:j] + [k] + sub[j + 1:]; v = vote(t, I, prio).mean()
                    if v > best[0]: best = (v, t)
            if best[1] is None: break
            cur, sub = best
        return sub
    sub = [max(pool, key=lambda k: acc[k])]
    while len(sub) < 7:
        rest = [k for k in pool if k not in sub]
        if crit == 'C2': f = lambda k: OK[np.ix_(sub + [k], I)].any(0).mean() + 1e-6 * acc[k]
        elif crit == 'C3': f = lambda k: -both[k, sub].mean()
        elif crit == 'C4': f = lambda k: -same[k, sub].mean() + 1e-6 * acc[k]
        else: f = lambda k: vote(sub + [k], I, prio).mean() + 1e-6 * acc[k]
        sub.append(max(rest, key=f))
    return sub


CRITS = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8']
NAME = dict(C0='现役 7 链', C1='单链最强 7', C2='最大覆盖', C3='最小同错', C4='最小错同答', C5='最大投票(直接)', C6='聚类家族+投票', C7='现役家族换最强', C8='现役局部换槽')
ALL = np.arange(N)

# ---- (a) 全集样本内
acc = OK.mean(1); prio = acc
both, same = pair_stats(ALL)
print(f'  候选库 oracle pass@{K} {100 * OK.any(0).mean():.2f};现役 pass@7 {100 * OK[DEP].any(0).mean():.2f};单链 现役 {" ".join(f"{100 * acc[k]:.1f}" for k in DEP)} | 库内最强 {100 * acc.max():.1f}', flush=True)
iu = np.triu_indices(7, 1)
def desc(sub):
    b = both[np.ix_(sub, sub)][iu].mean(); s = same[np.ix_(sub, sub)][iu].mean()
    return f'单链均 {100 * acc[sub].mean():.1f} 同错 {100 * b:.1f} 错同答 {100 * s:.1f} 错同答/同错 {s / b:.2f} pass@7 {100 * OK[sub].any(0).mean():.2f}'
print('  (a) 全集样本内(上界,设计=评估):', flush=True)
SUBA = {}
for c in CRITS:
    sub = build(ALL, c, prio, both, same, range(K)); SUBA[c] = sub; v = vote(sub, ALL, prio)
    print(f'    {c} {NAME[c]:10s} 投票 QM {100 * v.mean():.2f} IM {im(v, ALL):.2f} | {desc(sub)} | {[R[k] for k in sub]}', flush=True)

# ---- 随机组合:投票正确率由什么决定
rng = random.Random(0); top = sorted(range(K), key=lambda k: -acc[k])[:60]
X = []
for _ in range(1500):
    sub = rng.sample(top, 7); v = vote(sub, ALL, prio).mean()
    X.append((v, acc[sub].mean(), both[np.ix_(sub, sub)][iu].mean(), same[np.ix_(sub, sub)][iu].mean(), OK[sub].any(0).mean()))
X = np.array(X)
cor = lambda j: np.corrcoef(X[:, 0], X[:, j])[0, 1]
# 偏相关:控制平均单链
def pcor(j):
    A = np.c_[np.ones(len(X)), X[:, 1]]
    r0 = X[:, 0] - A @ np.linalg.lstsq(A, X[:, 0], rcond=None)[0]; rj = X[:, j] - A @ np.linalg.lstsq(A, X[:, j], rcond=None)[0]
    return np.corrcoef(r0, rj)[0, 1]
print(f'  随机 1500 组(单链前 60 条中抽 7):投票 QM 均 {100 * X[:, 0].mean():.2f} 范围 {100 * X[:, 0].min():.2f}–{100 * X[:, 0].max():.2f};现役位于第 '
      f'{100 * (X[:, 0] < vote(DEP, ALL, prio).mean()).mean():.0f} 百分位', flush=True)
print(f'    与投票正确率相关 r:单链均 {cor(1):+.2f} | 同错 {cor(2):+.2f}(控制单链后 {pcor(2):+.2f})| 错同答 {cor(3):+.2f}(控制后 {pcor(3):+.2f})| pass@7 {cor(4):+.2f}(控制后 {pcor(4):+.2f})', flush=True)

# ---- (b) 按库二折交叉
dbs = sorted(set(DB)); res = defaultdict(list); resi = defaultdict(list); pick = defaultdict(list)
for rep in range(10):
    r2 = random.Random(100 + rep); A = set(r2.sample(dbs, len(dbs) // 2))
    fa = np.array([i for i in range(N) if DB[i] in A]); fb = np.array([i for i in range(N) if DB[i] not in A])
    for Id, Ie in ((fa, fb), (fb, fa)):
        pr = OK[:, Id].mean(1); b, s = pair_stats(Id)
        v0 = vote(DEP, Ie, pr); q0, i0 = v0.mean(), im(v0, Ie)
        for c in CRITS:
            sub = build(Id, c, pr, b, s, range(K)); v = vote(sub, Ie, pr)
            res[c].append(100 * (v.mean() - q0)); resi[c].append(im(v, Ie) - i0); pick[c].append(tuple(sorted(sub)))
print('  (b) 按库二折 × 10(设计折选 7 链 → 另一折评估;Δ 对现役 7 链,均值 ± 标准差,正折数/20):', flush=True)
for c in CRITS[1:]:
    q = np.array(res[c]); m = np.array(resi[c])
    stab = np.mean([len(set(a) & set(b_)) for a, b_ in itertools.combinations(pick[c], 2)])
    print(f'    {c} {NAME[c]:10s} QM {q.mean():+.2f}±{q.std():.2f}({(q > 0).sum()}/20) IM {m.mean():+.2f}±{m.std():.2f}({(m > 0).sum()}/20) 选中集合两两重合 {stab:.1f}/7', flush=True)
pickle.dump(dict(SUBA={c: [R[k] for k in s] for c, s in SUBA.items()}), open(f'src/experiments/e337_dynamic_pool/combo_{ds}_{sp}.pkl', 'wb'))
