#!/usr/bin/env python3
"""e081 step 3: the decisive decomposition — WHY the 137 selection-layer turns are lost,
and whether any per-turn signal separates 'majority right' from 'minority right'."""
import json, re
from collections import Counter, defaultdict

R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]
N = len(R)
BLOC = {0,1,2,3}          # retrieval cluster e055/054/056/057
DIV  = {4,5,6,7}          # e005 / e007 / e020 / NL_only

def groups_of(r):
    g = defaultdict(list)
    for i, c in enumerate(r['cands']):
        if c['sig'] is not None: g[c['sig']].append(i)
    return g

# ---------- 1. decompose the 137 ----------
SEL = [r for r in R if r['oracle_ok'] and not r['pick_ok']]
kind = Counter(); samples = defaultdict(list)
for r in SEL:
    g = groups_of(r); p = r['pick']; psig = r['cands'][p]['sig']
    corr = [i for i in range(8) if r['cands'][i]['ts']]
    if psig is None:
        k = 'D. 全部执行失败/空 -> 回退'
    elif any(r['cands'][i]['sig'] == psig for i in corr):
        k = 'A. 簇选对了,簇内代表选错'     # fixable by intra-group representative choice
    elif all(r['cands'][i]['sig'] is None for i in corr):
        k = 'C. 正确候选本身执行失败/空'    # invisible to any exec rule
    else:
        k = 'B. 选错了簇'                  # needs cluster-level discrimination
    kind[k] += 1; samples[k].append(r)
print(f'=== 选择层 {len(SEL)} 轮的机制分解 ===')
for k, n in sorted(kind.items()):
    print(f'  {k:28s} {n:3d} ({100*n/len(SEL):4.1f}%)  = {100*n/N:.2f}pp')

# A-subtype: within the picked group, is a correct candidate present but not the min-index one?
A = samples['A. 簇选对了,簇内代表选错']
print(f'\n  --- A 类 {len(A)} 轮细看:同簇内既有对的又有错的 ---')
print('  说明同一执行签名(dev 库上结果相同)下 TS 判定仍不同 = 单库执行证据原理上不可分辨')
print(f'  这些轮任何"基于 dev 库执行签名"的规则都无法修复,除非改簇内代表选择准则')

# ---------- 2. the voting-bloc hypothesis ----------
print('\n=== 2. 检索簇是否形成"投票集团"压制少数派 ===')
B = samples['B. 选错了簇']
bloc_in_pick = sum(len([i for i in groups_of(r)[r['cands'][r['pick']]['sig']] if i in BLOC]) for r in B)
div_in_corr = 0; tot_corr = 0
for r in B:
    corr = [i for i in range(8) if r['cands'][i]['ts']]
    div_in_corr += len([i for i in corr if i in DIV]); tot_corr += len(corr)
print(f'  B 类 {len(B)} 轮中,被选(错)簇里平均含 {bloc_in_pick/max(len(B),1):.2f} 个检索簇候选(共4个)')
print(f'  B 类中正确候选有 {div_in_corr}/{tot_corr} = {100*div_in_corr/max(tot_corr,1):.0f}% 来自多样性四人组')

print('\n=== 3. 全局:多数派 vs 少数派谁对(所有存在分歧的轮) ===')
maj_ok = min_ok = nodis = 0
for r in R:
    g = groups_of(r)
    if len(g) <= 1: nodis += 1; continue
    big = max(g, key=lambda s: (len(g[s]), -min(g[s])))
    mo = any(r['cands'][i]['ts'] for i in g[big])
    others = [i for s in g if s != big for i in g[s]]
    io = any(r['cands'][i]['ts'] for i in others)
    maj_ok += mo; min_ok += (io and not mo)
dis = N - nodis
print(f'  无分歧(全部同签名) {nodis} 轮 ({100*nodis/N:.1f}%)')
print(f'  有分歧 {dis} 轮:最大簇含正确 {maj_ok} ({100*maj_ok/dis:.1f}%) / '
      f'仅少数簇含正确 {min_ok} ({100*min_ok/dis:.1f}%)')
print(f'  => 任何全局性"偏向少数派"的规则,最多赢 {min_ok} 轮,但要冒输掉 {maj_ok} 轮的风险')
print(f'  => 这就是 11 条规则全部失败的结构性原因:必须是【逐轮条件判别】而非全局偏好')

# ---------- 4. is the majority-vs-minority decision predictable? ----------
print('\n=== 4. 可分性探针:多数派对/少数派对 两组在现有证据上是否可分 ===')
feat = defaultdict(lambda: [[], []])
for r in R:
    g = groups_of(r)
    if len(g) <= 1: continue
    big = max(g, key=lambda s: (len(g[s]), -min(g[s])))
    mo = any(r['cands'][i]['ts'] for i in g[big])
    others = [i for s in g if s != big for i in g[s]]
    io = any(r['cands'][i]['ts'] for i in others)
    if mo == io: continue
    lab = 0 if mo else 1                              # 0 = majority right, 1 = minority right
    szs = sorted((len(v) for v in g.values()), reverse=True)
    feat['最大簇规模'][lab].append(szs[0])
    feat['簇数'][lab].append(len(g))
    feat['最大/次大簇差'][lab].append(szs[0] - (szs[1] if len(szs) > 1 else 0))
    feat['检索簇在最大簇中数量'][lab].append(len([i for i in g[big] if i in BLOC]))
    feat['多样组在最大簇中数量'][lab].append(len([i for i in g[big] if i in DIV]))
    feat['turn_id'][lab].append(r['turn_id'])
    feat['最大簇返回行数'][lab].append(r['cands'][g[big][0]]['n_rows'])
    feat['最大簇列数'][lab].append(r['cands'][g[big][0]]['n_cols'])
n0, n1 = len(feat['簇数'][0]), len(feat['簇数'][1])
print(f'  样本: 多数派对 {n0} 轮 / 少数派对 {n1} 轮')
print(f'  {"特征":22s} {"多数派对均值":>12s} {"少数派对均值":>12s} {"差":>8s}')
for k, (a, b) in feat.items():
    if not a or not b: continue
    ma, mb = sum(a)/len(a), sum(b)/len(b)
    print(f'  {k:22s} {ma:12.2f} {mb:12.2f} {mb-ma:+8.2f}')
