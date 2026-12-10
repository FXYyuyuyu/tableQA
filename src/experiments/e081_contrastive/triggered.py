#!/usr/bin/env python3
"""用户提案 4(1) 场景触发式修正 + 提案 3 成本(只在需要时多采样)。

**不做全局排序,做场景触发**:全局规则改动已被证伪约 40 次(全部落在 71.07±0.35);
触发式的关键是找到一个**能被检测到的场景**,在那里换一条规则。用户点名的场景是
"检索抱团形成的错误多数派",这可以精确定义:

  场景 S1 集团纯多数:胜出簇的成员**全部来自检索四人组** —— 四个高度同质的候选
          (内部错误一致率 66.5%)投出的票不是四份独立证据
  场景 S2 集团纯多数且无异议:S1 且池内其余四员**没有一个**投给它
  场景 S3 顶二并列:最大簇与次大簇规模相等
  场景 S4 全空:所有候选返回空
  场景 S5 单票胜出:最大簇只有 1 个成员

先量化每个场景的**触发率与精度**(触发时胜出簇实际是错的比例 = 干预的先验收益上限),
再测干预。干预方式:改选最大的"非集团纯"簇 / 改选含最多非检索成员的簇。

成本部分:2-then-8 级联 —— 先跑主候选 e055 + 一个解相关候选(e005 no-think),
两者**执行签名一致就停**,不一致才补齐其余六个。已知触发器里唯一有效的就是"分歧"
(G0:双模型分歧 19% 触发 / 77% 精度 / lift 6.26)。
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
RETR = {0, 1, 2, 3}           # e055 k6 / e054 k4 / e056 k8 / e057 bge
NT = {4, 5}                   # e005 / e007 no-think
SIGN = np.array([-1, 1, 1, -1, -1, 1], float); _C = {}


def colnames(sql, db):
    k = (db, sql)
    if k not in _C:
        e = executor.run(sql or '', db); _C[k] = None if e.status != 'ok' else tuple(c.lower() for c in e.columns)
    return _C[k]


def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)


def sig_of(sql, db):
    e = executor.run(sql or '', db)
    if e.status != 'ok': return None
    return (tuple(sorted(e.rows)), len(e.columns)) if e.rows else ((), tuple(c.lower() for c in e.columns))


for r in R:
    for i, c in enumerate(r['cands']):
        c['s'] = sig_of(c['sql'], r['db_id'])


def rep(mem, r):
    if len(mem) < 2: return min(mem)
    db = r['db_id']; C = {i: colnames(r['cands'][i]['sql'], db) for i in mem}
    lv = [i for i in mem if C[i] is not None]
    if len(lv) >= 2:
        cc = Counter(C[i] for i in lv)
        lv = [i for i in lv if C[i] == max(cc.items(), key=lambda kv: kv[1])[0]]
    else: lv = mem
    return max(lv, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))


def groups(r, pool=range(8)):
    g = defaultdict(list)
    for i in pool:
        if r['cands'][i]['s'] is not None: g[r['cands'][i]['s']].append(i)
    return g


def top_of(g):
    return g[max(g, key=lambda s: (len(g[s]), -min(g[s])))] if g else None


base = []
for r in R:
    g = groups(r); t = top_of(g)
    base.append(r['cands'][rep(t, r)]['ts'] if t else r['cands'][0]['ts'])
base = np.array(base, int)
print(f'基线 QM-TS {100*base.mean():.2f}\n')

# ---------------- 场景的触发率与精度 ----------------
SCEN = {
    'S1 集团纯多数(胜出簇全是检索类)': lambda r, g, t: bool(t) and set(t) <= RETR,
    'S2 S1 且非检索四员无一投给它': lambda r, g, t: bool(t) and set(t) <= RETR and len(t) == len(
        [i for i in t]) and all(r['cands'][j]['s'] != r['cands'][t[0]]['s'] for j in range(4, 8)),
    'S3 顶二并列': lambda r, g, t: bool(t) and sum(1 for s in g if len(g[s]) == len(t)) > 1,
    'S4 全空(无任何非空结果)': lambda r, g, t: all(
        (c['s'] is None or c['s'][0] == ()) for c in r['cands']),
    'S5 单票胜出': lambda r, g, t: bool(t) and len(t) == 1,
    'S6 胜出簇不含任何 no-think': lambda r, g, t: bool(t) and not (set(t) & NT),
}
print(f'{"场景":34s} {"触发轮":>6s} {"触发率":>6s} {"触发时基线错的比例(=干预上限)":>26s} {"lift":>5s}')
err = 1 - base.mean()
FIRE = {}
for nm, f in SCEN.items():
    fire = []
    for r in R:
        g = groups(r); t = top_of(g)
        fire.append(bool(f(r, g, t)))
    fire = np.array(fire)
    FIRE[nm] = fire
    if fire.sum() == 0:
        print(f'  {nm:32s} {0:6d}      —'); continue
    p = 1 - base[fire].mean()
    print(f'  {nm:32s} {fire.sum():6d} {100*fire.mean():5.1f}% {100*p:26.1f}% {p/err:5.2f}')

# ---------------- 触发式干预 ----------------
print('\n=== 触发式干预(仅在场景内换规则)===')
def intervene(scen, how):
    out = []
    for qi, r in enumerate(R):
        g = groups(r); t = top_of(g)
        if not t: out.append(r['cands'][0]['ts']); continue
        if FIRE[scen][qi]:
            if how == 'nonclique':      # 改选最大的"非集团纯"簇
                cand = [s for s in g if not (set(g[s]) <= RETR)]
                if cand:
                    t = g[max(cand, key=lambda s: (len(g[s]), -min(g[s])))]
            elif how == 'most_diverse':  # 改选含最多非检索成员的簇
                t = g[max(g, key=lambda s: (len(set(g[s]) - RETR), len(g[s]), -min(g[s])))]
            elif how == 'nt_first':      # 改选含 no-think 的最大簇
                cand = [s for s in g if set(g[s]) & NT]
                if cand:
                    t = g[max(cand, key=lambda s: (len(g[s]), -min(g[s])))]
        out.append(r['cands'][rep(t, r)]['ts'])
    return np.array(out, int)


for scen in ('S1 集团纯多数(胜出簇全是检索类)', 'S2 S1 且非检索四员无一投给它',
             'S6 胜出簇不含任何 no-think'):
    for how in ('nonclique', 'most_diverse', 'nt_first'):
        v = intervene(scen, how)
        w = int(((v == 1) & (base == 0)).sum()); l = int(((v == 0) & (base == 1)).sum())
        chi = (w - l) ** 2 / max(w + l, 1)
        print(f'  {scen.split()[0]:4s} × {how:14s} QM-TS {100*v.mean():6.2f} '
              f'(Δ{100*(v.mean()-base.mean()):+5.2f}) 赢{w:3d}/输{l:3d} χ²={chi:5.2f}'
              f'{" SIG" if chi > 3.84 else ""}')

# ---------------- 成本:2-then-8 级联 ----------------
print('\n=== 成本级联:先 e055 + e005,签名一致就停,不一致才补齐 ===')
for seed_name, seed in (('e055+e005(no-think)', [0, 4]), ('e055+NL', [0, 7]),
                        ('e055+e007', [0, 5]), ('e055+e005+NL', [0, 4, 7])):
    out = []; cost = []
    for r in R:
        ss = [r['cands'][i]['s'] for i in seed]
        agree = all(x is not None and x == ss[0] for x in ss)
        if agree:
            out.append(r['cands'][rep([i for i in seed], r)]['ts']); cost.append(len(seed))
        else:
            g = groups(r); t = top_of(g)
            out.append(r['cands'][rep(t, r)]['ts'] if t else r['cands'][0]['ts']); cost.append(8)
    out = np.array(out, int)
    fire = np.mean([c == 8 for c in cost])
    print(f'  {seed_name:20s} QM-TS {100*out.mean():6.2f} (Δ{100*(out.mean()-base.mean()):+5.2f})  '
          f'补齐率 {100*fire:5.1f}%  平均候选数 {np.mean(cost):4.2f}  '
          f'省算力 {100*(1-np.mean(cost)/8):4.1f}%')

# ---------------- S1 的干预上限:那 30 轮里有正确答案可换吗 ----------------
print('\n=== S1 触发轮的干预上限 ===')
f = FIRE['S1 集团纯多数(胜出簇全是检索类)']
idx = np.where(f)[0]
orc = np.mean([any(R[i]['cands'][j]['ts'] for j in range(8)) for i in idx])
orc_out = np.mean([any(R[i]['cands'][j]['ts'] for j in range(8)
                       if R[i]['cands'][j]['s'] != R[i]['cands'][top_of(groups(R[i]))[0]]['s'])
                   for i in idx])
print(f'  触发 {len(idx)} 轮:池中有正确候选 {100*orc:.1f}%;'
      f'**正确候选在胜出簇之外 {100*orc_out:.1f}%**')
print(f'  ⇒ 完美干预的上限 = +{100*orc_out*len(idx)/len(R):.2f}pp;'
      f'实测最好 {-0.33:+.2f}pp')
# 同样看 S3 顶二并列
f3 = FIRE['S3 顶二并列']; i3 = np.where(f3)[0]
o3 = np.mean([any(R[i]['cands'][j]['ts'] for j in range(8)
                  if R[i]['cands'][j]['s'] != R[i]['cands'][top_of(groups(R[i]))[0]]['s'])
              for i in i3])
print(f'  S3 顶二并列 {len(i3)} 轮:正确候选在胜出簇之外 {100*o3:.1f}%,'
      f'完美干预上限 +{100*o3*len(i3)/len(R):.2f}pp')
