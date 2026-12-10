#!/usr/bin/env python3
"""e098 结构感知跨桶检索:离线验证(先看召回/精确率,确认后再生成)。

设计(用户方案 1):**多路召回 + 融合排序**
  路 1  原 classify_op 硬分桶 + 词元重叠(保持常规查询不变)
  路 2  **结构标签索引**(has_except / has_intersect / has_groupby / has_orderby_limit /
        has_nested / has_agg),独立于 op 桶,跨全库按结构筛后再按词元排序
  融合  路1 取 top-(k−m),路 2 取 top-m,去重,合并
  触发  仅当问句含该结构线索 **且** 所在 op 桶内该结构占比 < 阈值 τ 时启用路 2
        (否则完全走原路,保证 70% 常规查询零改动)

离线指标(用户方案 2):
  召回率  gold 需要结构 X 的轮次中,top-k 含 ≥1 条 X 示例的比例
  零召回  top-k 一条 X 都没有的比例(重点看下降幅度)
  精确率  ① 召回示例与问句的平均词元重叠(不能被结构筛掉太多)
          ② 召回示例结构与 **gold** 结构一致的比例(不是"塞进去就算")
"""
import json, os, re, sys
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from mtsql.planning.transition import TransitionIndex, classify_op, _toks

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); TI = TransitionIndex('sparc')
byd = defaultdict(list)
for q, r in enumerate(R): byd[str(r['dialog_id'])].append(q)
for d in byd: byd[d].sort(key=lambda q: R[q]['turn_id'])
PREVQ = {}
for d, v in byd.items():
    for k, q in enumerate(v): PREVQ[q] = R[v[k-1]]['question'] if k else ''
def norm(s): return ' ' + re.sub(r'\s+', ' ', (s or '').lower()) + ' '
STRUCT = {
    'except':   (lambda s: 'except' in s or 'not in' in s,
                 r'\b(not|never|without|except|excluding|other than|no )\b'),
    'intersect': (lambda s: 'intersect' in s, r'\bboth\b|\band also\b|\bas well as\b'),
    'nested':   (lambda s: s.count('select') > 1,
                 r'\b(the most|the least|more than the|less than the|above average|below average|'
                 r'than any|compared to)\b'),
    'groupby':  (lambda s: bool(re.search(r'\bgroup by\b', s)),
                 r'\b(each|per |for every|respectively|by each|group)\b'),
    'orderlimit': (lambda s: bool(re.search(r'\border by\b', s)) and bool(re.search(r'\blimit\b', s)),
                   r'\b(the most|the least|the largest|the smallest|the highest|the lowest|maximum|'
                   r'minimum|oldest|youngest|longest|shortest|top)\b'),
    'agg':      (lambda s: bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s)),
                 r'\b(how many|number of|count of|average|total)\b'),
}
ALL = [e for v in TI.buckets.values() for e in v]
# 结构标签索引:结构 -> 该结构的全部训练示例
SIDX = {k: [e for e in ALL if f(norm(e['cur_sql']))] for k, (f, _) in STRUCT.items()}
BFRAC = {op: {k: sum(1 for e in v if f(norm(e['cur_sql']))) / max(len(v), 1)
              for k, (f, _) in STRUCT.items()} for op, v in TI.buckets.items()}
print('结构标签索引规模:' + ', '.join(f'{k} {len(v)}' for k, v in SIDX.items()))
def base_retrieve(q, k=6):
    try: return TI.retrieve(R[q]['question'], k=k, prev_q=PREVQ[q]) or []
    except Exception: return []
def cues(q):
    ql = norm(R[q]['question'])
    return [k for k, (f, pat) in STRUCT.items() if re.search(pat, ql)]
def v2_retrieve(q, k=6, m=2, tau=0.15):
    """多路召回 + 融合。"""
    r1 = base_retrieve(q, k)
    cs = cues(q)
    op = classify_op(R[q]['question'])
    need = [c for c in cs if BFRAC.get(op, {}).get(c, 0.0) < tau]
    if not need: return r1, False
    qt = _toks(R[q]['question'])
    add = []
    per = max(1, m // len(need))
    for c in need:
        pool = SIDX[c]
        rank = sorted(pool, key=lambda e: -len(qt & _toks(e['cur_q'])))
        add += rank[:per]
    seen = set(); out = []
    for e in r1[:max(k - len(add), 1)] + add:
        key = (e['prev_sql'], e['cur_q'], e['cur_sql'])
        if key in seen: continue
        seen.add(key); out.append(e)
    return out[:k], True
print('\n=== 离线召回/精确率对照(k=6, m=2, τ=0.15)===')
print(f'  {"结构":12s} {"轮数":>5s} {"召回率(原)":>10s} {"召回率(v2)":>10s} '
      f'{"零召回(原)":>10s} {"零召回(v2)":>10s} {"零召回降幅":>10s}')
CB = {q: base_retrieve(q) for q in range(N)}
CV = {}
for q in range(N): CV[q] = v2_retrieve(q)[0]
fired = sum(1 for q in range(N) if v2_retrieve(q)[1])
for k_, (f, pat) in STRUCT.items():
    idx = [q for q in range(N) if f(norm(R[q]['gold']))]
    if len(idx) < 10: continue
    r0 = np.mean([any(f(norm(e['cur_sql'])) for e in CB[q]) for q in idx])
    r2 = np.mean([any(f(norm(e['cur_sql'])) for e in CV[q]) for q in idx])
    z0, z2 = 1 - r0, 1 - r2
    print(f'  {k_:12s} {len(idx):5d} {100*r0:9.1f}% {100*r2:9.1f}% {100*z0:9.1f}% '
          f'{100*z2:9.1f}% {100*(z0-z2)/max(z0,1e-9):9.1f}%')
print(f'\n  路 2 触发轮数 {fired}({100*fired/N:.1f}%)')
print('\n=== 精确率监控(确保不是靠塞噪声换召回)===')
def lexov(q, ds):
    qt = _toks(R[q]['question'])
    return np.mean([len(qt & _toks(e['cur_q'])) for e in ds]) if ds else 0.0
def struct_match(q, ds):
    g = norm(R[q]['gold'])
    gs = {k for k, (f, _) in STRUCT.items() if f(g)}
    if not ds: return 0.0
    return np.mean([len(gs & {k for k, (f, _) in STRUCT.items() if f(norm(e['cur_sql']))})
                    / max(len(gs | {k for k, (f, _) in STRUCT.items() if f(norm(e['cur_sql']))}), 1)
                    for e in ds])
fq = [q for q in range(N) if v2_retrieve(q)[1]]
print(f'  {"指标":34s} {"原检索":>9s} {"v2":>9s} {"Δ":>7s}')
for nm, fn, sub in (('与问句的平均词元重叠(全量)', lexov, range(N)),
                    ('与问句的平均词元重叠(触发轮)', lexov, fq),
                    ('示例结构与 gold 结构 Jaccard(全量)', struct_match, range(N)),
                    ('示例结构与 gold 结构 Jaccard(触发轮)', struct_match, fq)):
    a = np.mean([fn(q, CB[q]) for q in sub]); b = np.mean([fn(q, CV[q]) for q in sub])
    print(f'  {nm:34s} {a:9.3f} {b:9.3f} {b-a:+7.3f}')
print('\n=== 阈值/条数敏感性 ===')
print(f'  {"τ":>5s} {"m":>3s} {"触发轮":>6s} {"零召回总降幅":>11s} {"词元重叠Δ(触发轮)":>16s}')
for tau in (0.05, 0.10, 0.15, 0.25):
    for m in (1, 2, 3):
        cv = {}; fr = 0
        for q in range(N):
            d, f_ = v2_retrieve(q, 6, m, tau); cv[q] = d; fr += f_
        tot0 = tot2 = 0
        for k_, (f, pat) in STRUCT.items():
            idx = [q for q in range(N) if f(norm(R[q]['gold']))]
            if len(idx) < 10: continue
            tot0 += sum(1 for q in idx if not any(f(norm(e['cur_sql'])) for e in CB[q]))
            tot2 += sum(1 for q in idx if not any(f(norm(e['cur_sql'])) for e in cv[q]))
        fqq = [q for q in range(N) if v2_retrieve(q, 6, m, tau)[1]]
        d = np.mean([lexov(q, cv[q]) for q in fqq]) - np.mean([lexov(q, CB[q]) for q in fqq]) \
            if fqq else 0.0
        print(f'  {tau:5.2f} {m:3d} {fr:6d} {100*(tot0-tot2)/max(tot0,1):10.1f}% {d:+16.3f}')

# ---------------- 剔除已饱和的 agg,重扫参数 ----------------
print('\n' + '=' * 74)
print('剔除 agg(原召回率已 97.3%,加它只会挤掉别的)后重扫')
print('=' * 74)
SKIP = {'agg'}
def v2b(q, k=6, m=2, tau=0.15):
    r1 = base_retrieve(q, k)
    op = classify_op(R[q]['question'])
    need = [c for c in cues(q) if c not in SKIP and BFRAC.get(op, {}).get(c, 0.0) < tau]
    if not need: return r1, False
    qt = _toks(R[q]['question'])
    add = []; per = max(1, m // len(need))
    for c in need:
        add += sorted(SIDX[c], key=lambda e: -len(qt & _toks(e['cur_q'])))[:per]
    seen = set(); out = []
    for e in r1[:max(k - len(add), 1)] + add:
        kk = (e['prev_sql'], e['cur_q'], e['cur_sql'])
        if kk in seen: continue
        seen.add(kk); out.append(e)
    return out[:k], True
print(f'  {"τ":>5s} {"m":>3s} {"触发轮":>6s} {"零召回总降幅":>11s} {"词元重叠Δ":>10s} {"结构JaccardΔ":>12s}')
BESTP = None
for tau in (0.10, 0.15, 0.25, 0.40):
    for m in (2, 3):
        cv = {}; fr = 0
        for q in range(N):
            d, f_ = v2b(q, 6, m, tau); cv[q] = d; fr += f_
        tot0 = tot2 = 0
        for k_, (f, pat) in STRUCT.items():
            if k_ in SKIP: continue
            idx = [q for q in range(N) if f(norm(R[q]['gold']))]
            if len(idx) < 10: continue
            tot0 += sum(1 for q in idx if not any(f(norm(e['cur_sql'])) for e in CB[q]))
            tot2 += sum(1 for q in idx if not any(f(norm(e['cur_sql'])) for e in cv[q]))
        fqq = [q for q in range(N) if v2b(q, 6, m, tau)[1]]
        dl = (np.mean([lexov(q, cv[q]) for q in fqq]) -
              np.mean([lexov(q, CB[q]) for q in fqq])) if fqq else 0.0
        ds = (np.mean([struct_match(q, cv[q]) for q in fqq]) -
              np.mean([struct_match(q, CB[q]) for q in fqq])) if fqq else 0.0
        red = 100*(tot0-tot2)/max(tot0, 1)
        print(f'  {tau:5.2f} {m:3d} {fr:6d} {red:10.1f}% {dl:+10.3f} {ds:+12.3f}')
        if BESTP is None or red > BESTP[0]: BESTP = (red, tau, m)
print(f'\n  ★选定 τ={BESTP[1]}, m={BESTP[2]}(零召回降幅 {BESTP[0]:.1f}%)')
cv = {}; 
for q in range(N): cv[q] = v2b(q, 6, BESTP[2], BESTP[1])[0]
print(f'\n  逐结构(τ={BESTP[1]}, m={BESTP[2]}):')
print(f'  {"结构":12s} {"轮数":>5s} {"召回率(原)":>10s} {"召回率(v2)":>10s} {"零召回降幅":>10s}')
for k_, (f, pat) in STRUCT.items():
    idx = [q for q in range(N) if f(norm(R[q]['gold']))]
    if len(idx) < 10: continue
    r0 = np.mean([any(f(norm(e['cur_sql'])) for e in CB[q]) for q in idx])
    r2 = np.mean([any(f(norm(e['cur_sql'])) for e in cv[q]) for q in idx])
    print(f'  {k_:12s} {len(idx):5d} {100*r0:9.1f}% {100*r2:9.1f}% '
          f'{100*((1-r0)-(1-r2))/max(1-r0,1e-9):9.1f}%')
json.dump({'tau': BESTP[1], 'm': BESTP[2], 'skip': list(SKIP)},
          open('src/experiments/e081_contrastive/_retr_v2_cfg.json', 'w'))
print('  配置已存 _retr_v2_cfg.json')
