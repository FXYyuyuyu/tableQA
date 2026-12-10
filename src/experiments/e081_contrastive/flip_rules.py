#!/usr/bin/env python3
"""用户三条新提案的精确实现与验证。

提案1  73.8% 簇间错误是"错误簇本身就是绝对多数派" ⇒ 削弱对错误簇贡献大的候选
提案2  只在极端高风险场景触发翻转,其余完全保留原规则
       (1) no-think 零存在硬翻转:最大簇中 no-think 数 = 0 ⇒ 改选第二大簇
       (2) NL-only 退出投票,仅在并列(投票完全失效)时作独立仲裁
提案3  SORT 类型是生成端短板 ⇒ 换掉边际最低的检索候选,加排序专属通道
       —— 本脚本先验证前提:SORT 上的 oracle 是高是低?高=选择端问题,低=生成端问题

⚠️ 与第 34.6 节的区别:那里测的干预是"改选最大的非集团纯簇 / 含最多非检索成员的簇 /
含 no-think 的最大簇",**没有测过"直接改选第二大簇"**,也没测过"NL 退出投票只作仲裁"。
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql import executor
from mtsql.planning.transition import classify_op

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
RETR = {0, 1, 2, 3}; NT = {4, 5}; NL = 7
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_E = {}
def ex(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(rows=tuple(sorted(e.rows)), ncol=len(e.columns),
                 cols=tuple(c.lower() for c in e.columns))
    return _E[k]
def sig(i, r):
    e = ex(r['cands'][i]['sql'], r['db_id'])
    if e is None: return None
    return (e['rows'], e['ncol']) if e['rows'] else ((), e['cols'])
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def stage2(mem, r):
    if len(mem) < 2: return min(mem)
    cc = Counter(ex(r['cands'][i]['sql'], r['db_id'])['cols'] for i in mem
                 if ex(r['cands'][i]['sql'], r['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if ex(r['cands'][i]['sql'], r['db_id'])
               and ex(r['cands'][i]['sql'], r['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(r['cands'][i]['sql'])), -i))
def groups(r, pool):
    g = defaultdict(list)
    for i in pool:
        s = sig(i, r)
        if s is not None: g[s].append(i)
    return g
def ordered(g):
    return [g[s] for s in sorted(g, key=lambda s: (-len(g[s]), min(g[s])))]

P8 = list(range(8))
base = np.array([(lambda o: R[q]['cands'][stage2(o[0], R[q])]['ts'] if o
                  else R[q]['cands'][0]['ts'])(ordered(groups(R[q], P8)))
                 for q in range(len(R))], int)
print(f'基线 QM-TS {100*base.mean():.2f}\n')

# ================= 提案 3 的前提验证 =================
print('=' * 74)
print('提案 3 前提验证:SORT 弱是生成端还是选择端?')
print('=' * 74)
OP = np.array([classify_op(r['question']) for r in R])
orc = np.array([any(c['ts'] for c in r['cands']) for r in R], int)
best1 = np.array([r['cands'][0]['ts'] for r in R], int)
print(f'  {"查询类型":12s} {"轮数":>5s} {"规则":>7s} {"池oracle":>8s} {"最强单候选":>9s} '
      f'{"选择缺口":>8s} {"生成缺口":>8s}')
for o in ('SCRATCH', 'REFINE', 'AGGREGATE', 'SORT', 'SET'):
    m = OP == o
    if m.sum() < 15: continue
    print(f'  {o:12s} {m.sum():5d} {100*base[m].mean():7.2f} {100*orc[m].mean():8.2f} '
          f'{100*best1[m].mean():9.2f} {100*(orc[m].mean()-base[m].mean()):8.2f} '
          f'{100*(1-orc[m].mean()):8.2f}')
m = OP == 'SORT'
print(f'\n  SORT:池 oracle {100*orc[m].mean():.2f} vs 全局 {100*orc.mean():.2f} '
      f'({100*(orc[m].mean()-orc.mean()):+.2f});'
      f'选择缺口 {100*(orc[m].mean()-base[m].mean()):.2f} vs 全局 '
      f'{100*(orc.mean()-base.mean()):.2f}')
sortsql = [r for q, r in enumerate(R) if m[q]]
has_ob = np.mean([bool(re.search(r'\border by\b', (r['gold'] or '').lower())) for r in sortsql])
has_lim = np.mean([bool(re.search(r'\blimit\b', (r['gold'] or '').lower())) for r in sortsql])
print(f'  SORT 轮的 gold:含 ORDER BY {100*has_ob:.1f}%,含 LIMIT {100*has_lim:.1f}%')

# ================= 提案 1:对错误簇贡献大的候选 =================
print('\n' + '=' * 74)
print('提案 1:削弱"对错误簇贡献大"的候选')
print('=' * 74)
badc = Counter(); goodc = Counter()
for q, r in enumerate(R):
    o = ordered(groups(r, P8))
    if not o: continue
    top = o[0]
    ok = any(r['cands'][i]['ts'] for i in top)
    for i in top: (goodc if ok else badc)[i] += 1
print(f'  {"候选":26s} {"在错误胜出簇":>10s} {"在正确胜出簇":>10s} {"坏/好 比":>8s}')
ratio = {}
for i in P8:
    ratio[i] = badc[i] / max(goodc[i], 1)
    print(f'  {NAMES[i]:24s} {badc[i]:10d} {goodc[i]:10d} {ratio[i]:8.3f}')
print('\n  按"坏/好比"降权(该候选在最大簇计票时权重 w),端到端:')
for w in (0.9, 0.7, 0.5, 0.0):
    worst = max(ratio, key=ratio.get)
    out = []
    for q, r in enumerate(R):
        g = groups(r, P8)
        if not g: out.append(r['cands'][0]['ts']); continue
        sc = lambda s: (sum(w if i == worst else 1.0 for i in g[s]), -min(g[s]))
        mem = g[max(g, key=sc)]
        out.append(r['cands'][stage2(mem, r)]['ts'])
    out = np.array(out, int)
    ww = int(((out == 1) & (base == 0)).sum()); ll = int(((out == 0) & (base == 1)).sum())
    print(f'    {NAMES[worst]} 权重 {w:.1f}  QM-TS {100*out.mean():6.2f} '
          f'(Δ{100*(out.mean()-base.mean()):+5.2f}) 赢{ww:3d}/输{ll:3d}')

# ================= 提案 2(1):no-think 零存在硬翻转 =================
print('\n' + '=' * 74)
print('提案 2(1):最大簇 no-think 数 = 0 ⇒ 改选第二大簇')
print('=' * 74)
def flip_nt(cond_extra=None):
    out = []; fired = 0; win = 0; lose = 0
    for q, r in enumerate(R):
        o = ordered(groups(r, P8))
        if not o: out.append(r['cands'][0]['ts']); continue
        top = o[0]
        pick = top
        if len(o) >= 2 and not (set(top) & NT) and (cond_extra is None or cond_extra(o)):
            fired += 1; pick = o[1]
        v = r['cands'][stage2(pick, r)]['ts']
        b = r['cands'][stage2(top, r)]['ts']
        if pick is not top:
            win += (v and not b); lose += (b and not v)
        out.append(v)
    return np.array(out, int), fired, win, lose
print(f'  {"变体":34s} {"触发":>5s} {"QM-TS":>7s} {"Δ":>6s} {"翻对/翻错":>10s}')
VARS = [('无条件:top 无 no-think 就翻', None),
        ('加条件:第二簇含 no-think', lambda o: bool(set(o[1]) & NT)),
        ('加条件:规模差 ≤1', lambda o: len(o[0]) - len(o[1]) <= 1),
        ('加条件:规模差 ≤2', lambda o: len(o[0]) - len(o[1]) <= 2),
        ('加条件:第二簇含 no-think 且规模差 ≤2',
         lambda o: bool(set(o[1]) & NT) and len(o[0]) - len(o[1]) <= 2),
        ('加条件:top 全是检索类', lambda o: set(o[0]) <= RETR)]
for nm, cond in VARS:
    v, f, w_, l_ = flip_nt(cond)
    print(f'  {nm:34s} {f:5d} {100*v.mean():7.2f} {100*(v.mean()-base.mean()):+6.2f} '
          f'{w_:4d}/{l_:<5d}')

# ================= 提案 2(2):NL 退出投票,仅并列时仲裁 =================
print('\n' + '=' * 74)
print('提案 2(2):NL-only 退出投票,仅在并列时作独立仲裁')
print('=' * 74)
P7 = [i for i in P8 if i != NL]
b7 = np.array([(lambda o: R[q]['cands'][stage2(o[0], R[q])]['ts'] if o
                else R[q]['cands'][0]['ts'])(ordered(groups(R[q], P7)))
               for q in range(len(R))], int)
print(f'  对照:7 候选(去 NL)QM-TS {100*b7.mean():.2f}(Δ{100*(b7.mean()-base.mean()):+.2f})')
def nl_arbiter(gap_max):
    out = []; fired = 0
    for q, r in enumerate(R):
        g = groups(r, P7); o = ordered(g)
        if not o: out.append(r['cands'][0]['ts']); continue
        pick = o[0]
        if len(o) >= 2 and len(o[0]) - len(o[1]) <= gap_max:
            s_nl = sig(NL, r)
            if s_nl is not None:
                cand = [m for m in o if sig(m[0], r) == s_nl]
                if cand: fired += 1; pick = cand[0]
                elif gap_max >= 0:                       # NL 独立于所有簇 ⇒ 直接采 NL
                    fired += 1
                    out.append(r['cands'][NL]['ts']); continue
        out.append(r['cands'][stage2(pick, r)]['ts'])
    return np.array(out, int), fired
for gm in (0, 1, 2):
    v, f = nl_arbiter(gm)
    w_ = int(((v == 1) & (base == 0)).sum()); l_ = int(((v == 0) & (base == 1)).sum())
    print(f'  并列判据 规模差 ≤{gm}:触发 {f:4d} 轮  QM-TS {100*v.mean():6.2f} '
          f'(vs 8候选 {100*(v.mean()-base.mean()):+5.2f} / vs 7候选 '
          f'{100*(v.mean()-b7.mean()):+5.2f})  赢{w_}/输{l_}')
