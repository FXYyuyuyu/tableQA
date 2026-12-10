#!/usr/bin/env python3
"""候选级置信度(真实 token 对数概率)能不能用于选择?

两问:
(1) 轮内配对 AUC —— 同一轮里,置信度更高的候选是否更可能正确?
    对标:数票 67.0 / 列名多数票 61.5 / e081 的**自报**置信度跨候选 57.7。
(2) 端到端 —— 作为票权、作为簇内代表、作为平局判据,能否兑现成分数?
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, HERE)
from diagnose import load, make_pick

R = [json.loads(l) for l in open(f'{HERE}/cache27.jsonl', encoding='utf-8')]
C = {(r['dialog_id'], r['turn_id']): r['conf']
     for r in (json.loads(l) for l in open(f'{HERE}/conf.jsonl', encoding='utf-8'))}
NAMES, SIG, COL, FRM, TXT, TS, DLG = load(f'{HERE}/cache27.jsonl', sig_from_cache=False)
NC = len(NAMES)
NT = len(R)


def conf_vec(t, key='mean'):
    """该轮 6 个候选的置信度;缺失记 -inf。"""
    c = C.get((R[t]['dialog_id'], R[t]['turn_id']))
    out = np.full(NC, -np.inf)
    if not c:
        return out
    for i, x in enumerate(c):
        if isinstance(x, dict) and key in x:
            out[i] = x[key]
    return out


MEAN = np.array([conf_vec(t, 'mean') for t in range(NT)])
SUM = np.array([conf_vec(t, 'sum') for t in range(NT)])
NTOK = np.array([[(c[i].get('n', 0) if isinstance(c[i], dict) else 0) for i in range(NC)]
                 for c in (C.get((r['dialog_id'], r['turn_id']), [{}] * NC) for r in R)], float)

ok_cov = np.isfinite(MEAN).all(1).mean()
print(f'打分覆盖:全部 6 个候选都有分数的轮次 {100*ok_cov:.1f}%')

# ---------- (1) 轮内配对 AUC ----------
def auc(vec, mask_same_sig=False):
    w = n = 0.0
    ties = 0
    for t in range(NT):
        ts = TS[t]
        if ts.all() or not ts.any():
            continue
        v = vec[t]
        for a in np.where(ts)[0]:
            for b in np.where(~ts)[0]:
                if not np.isfinite(v[a]) or not np.isfinite(v[b]):
                    continue
                if mask_same_sig and SIG[t][a] != SIG[t][b]:
                    continue
                n += 1
                if v[a] > v[b]:
                    w += 1
                elif v[a] == v[b]:
                    w += 0.5; ties += 1
    return 100 * w / max(n, 1), int(n), 100 * ties / max(n, 1)


print('\n=== (1) 轮内配对 AUC(50 = 无信息)===')
for nm, v in (('平均 token 对数概率', MEAN), ('总对数概率(含长度)', SUM),
              ('token 数(越短越好)', -NTOK)):
    a, n, tie = auc(v)
    print(f'  {nm:<22} AUC {a:5.1f}   (配对 {n}, 打平 {tie:.1f}%)')
print('  对标: 簇大小(数票) 67.0 | 列名多数票 61.5 | e081 自报置信度(跨候选) 57.7')

a, n, _ = auc(MEAN, mask_same_sig=True)
print(f'\n  同簇内(执行结果相同的候选之间)      AUC {a:5.1f}  (配对 {n})  ← 簇内代表用得上吗')


def cond_auc(vec):
    """控制簇大小:只比较**簇大小相同、执行结果不同**的(正,错)候选对。
    簇内历史表示种数 / 解题程式种数都是在这一步归零的;置信度能否过这一关,
    决定它是否带来数票之外的新信息。"""
    w = n = 0.0
    for t in range(NT):
        ts = TS[t]
        if ts.all() or not ts.any():
            continue
        cnt = Counter(s for s in SIG[t] if s is not None)
        v = vec[t]
        for a in np.where(ts)[0]:
            for b in np.where(~ts)[0]:
                sa, sb = SIG[t][a], SIG[t][b]
                if sa is None or sb is None or sa == sb or cnt[sa] != cnt[sb]:
                    continue
                if not (np.isfinite(v[a]) and np.isfinite(v[b])):
                    continue
                n += 1
                w += 1.0 if v[a] > v[b] else (0.5 if v[a] == v[b] else 0.0)
    return 100 * w / max(n, 1), int(n)


a, n = cond_auc(MEAN)
print(f'  ★控制簇大小后(同票数、不同结果)       AUC {a:5.1f}  (配对 {n})  ← 数票之外有无新信息')

# ---------- (2) 端到端 ----------
SIGNF = np.array([-1, 1, 1, -1, -1, 1], float)


def clusters(t):
    g = defaultdict(list)
    for i, s in enumerate(SIG[t]):
        if s is not None:
            g[s].append(i)
    return g


def pick_with(t, cluster_score, member_score=None):
    g = clusters(t)
    if not g:
        return 0
    best = max(g, key=lambda s: cluster_score(t, s, g[s]))
    mem = g[best]
    if len(mem) < 2:
        return min(mem)
    if member_score is not None:
        return max(mem, key=lambda i: member_score(t, i))
    lv = [i for i in mem if COL[t][i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[t][i] for i in lv)
        top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[t][i] == top] or mem
    else:
        lv = mem
    return max(lv, key=lambda i: (FRM[t][i], -i))


def wconf(t, i, T=1.0):
    v = MEAN[t][i]
    return 0.0 if not np.isfinite(v) else float(np.exp(v / T))


RULES = [
    ('R0 现用:簇大小(等权)', lambda t, s, m: (len(m), -min(m)), None),
    ('置信度加权计票 exp(mean)', lambda t, s, m: (sum(wconf(t, i) for i in m), -min(m)), None),
    ('置信度加权计票 exp(mean/0.5)', lambda t, s, m: (sum(wconf(t, i, .5) for i in m), -min(m)), None),
    ('簇内最高置信度计票', lambda t, s, m: (max(MEAN[t][i] for i in m), -min(m)), None),
    ('簇平均置信度计票', lambda t, s, m: (float(np.mean([MEAN[t][i] for i in m])), -min(m)), None),
    ('簇大小,平局比置信度', lambda t, s, m: (len(m), max(MEAN[t][i] for i in m), -min(m)), None),
    ('簇大小 + 簇内代表改用置信度', lambda t, s, m: (len(m), -min(m)),
     lambda t, i: MEAN[t][i]),
    ('置信度直接选(不投票)', lambda t, s, m: (max(MEAN[t][i] for i in m),),
     lambda t, i: MEAN[t][i]),
]

print('\n=== (2) 端到端(全量 1203 轮,其余环节与部署一致)===')
uq = sorted(set(DLG.tolist())); rng = np.random.RandomState(0)
base_ok = None
for nm, cs, ms in RULES:
    ok = np.array([TS[t][pick_with(t, cs, ms)] for t in range(NT)])
    byd = defaultdict(list)
    for v, g in zip(ok, DLG):
        byd[g].append(v)
    im = 100 * float(np.mean([all(v) for v in byd.values()]))
    qm = 100 * ok.mean()
    if base_ok is None:
        base_ok, base = ok, qm
        print(f'  {nm:<28} QM-TS {qm:6.2f} | IM-TS {im:5.2f}   (基准)')
        continue
    w = int((ok & ~base_ok).sum()); l = int((~ok & base_ok).sum())
    d = ok.astype(int) - base_ok.astype(int)
    bd = defaultdict(list)
    for v, g in zip(d, DLG):
        bd[g].append(v)
    bo = []
    for _ in range(2000):
        smp = rng.choice(uq, len(uq), replace=True)
        bo.append(100 * sum(sum(bd[x]) for x in smp) / max(sum(len(bd[x]) for x in smp), 1))
    bo = np.array(bo)
    print(f'  {nm:<28} QM-TS {qm:6.2f} | IM-TS {im:5.2f} | Δ {qm-base:+5.2f} | 赢/输 {w}/{l} '
          f'| 95%CI [{np.percentile(bo,2.5):+.2f},{np.percentile(bo,97.5):+.2f}] '
          f'| P(Δ>0) {100*(bo>0).mean():.0f}%')
