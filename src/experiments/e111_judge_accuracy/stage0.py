#!/usr/bin/env python3
"""e111 阶段 0(零模型调用):拆开 e107 V1 小实例判官在修正部署范围里的剩余空间,并画错误画像。

部署范围(用户确认):胜出簇 ≤3 票(共 6 票)的轮,只做 X 团间成对(胜出簇代表 vs 第二大簇代表)。
A 范围账:成对总数 / 找到区分实例 / 对错不同(异议方对 n1、数票对 n2)/ V1 赢、漏、错、无裁决 / 找不到实例损失的上限。
B 错误画像:全部 X 团间决定性对,按分歧维度、结果形态、实例大小、外键、轮次、票数分组,报 TPR(异议方对时改判率)、
  FPR(数票对时改判率)与均衡判准 —— 均衡判准不受"数票对的比例"影响,可跨票数桶比较。
C 顺序偏置与未给出裁决。
test-suite 判定与 gold 只用于测量。
"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
E107 = os.path.join(os.path.dirname(HERE), 'e107_distinguish')
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e105_vote_refine'))
sys.path.insert(0, E107)
from common import NT, TS, SQL, OLD8B, rep
from diagnose import feats, diff_dims, prev_t, ACC_SQL, PICK

KX = 'X 团间(对第二大团)'
POOL = OLD8B
PAIRS = {p['t']: p for p in (json.loads(l) for l in open(os.path.join(E107, 'pairs_d6.jsonl'), encoding='utf-8'))
         if p['kind'] == KX}
RECS = {}
for l in open(os.path.join(E107, 'judge_small_records.jsonl'), encoding='utf-8'):
    r = json.loads(l)
    if r['kind'] == KX:
        RECS[r['t']] = r
FK = json.load(open(os.path.join(E107, 'fk_viol.json'), encoding='utf-8'))

items = []
for t in range(NT):
    k, best, g = PICK[t]
    if not g or len(g) < 2:
        continue
    others = sorted((s for s in g if s != best), key=lambda s: (-len(g[s]), min(g[s])))
    w, r = POOL[k], POOL[rep(POOL, t, g[others[0]])]
    p = PAIRS.get(t)
    if p is not None:
        assert (p['w'], p['r']) == (w, r), t
    tw, tr = bool(TS[w][t]), bool(TS[r][t])
    it = dict(t=t, votes=len(g[best]), scope=len(g[best]) <= 3, found=p is not None, tw=tw, tr=tr, dec=tw != tr)
    if p is not None:
        rec = RECS[t]
        it.update(o1=rec['o1'], o2=rec['o2'], switch=rec['o1'] == 'B' and rec['o2'] == 'A',
                  keep=rec['o1'] == 'A' and rec['o2'] == 'B', noverdict=not (rec['o1'] and rec['o2']),
                  r_gold=p['r_eq_gold'], w_gold=p['w_eq_gold'], fk=FK.get(f'{t}|{KX}', False),
                  inst_rows=sum(len(rows) for _, rows in p['inst'].values()),
                  w_rows=len(p['view_w'][1]), r_rows=len(p['view_r'][1]),
                  w_cols=len(p['view_w'][0]), r_cols=len(p['view_r'][0]))
        pv = prev_t(t)
        dims, _ = diff_dims(feats(SQL[w][t]), feats(SQL[r][t]), feats(ACC_SQL[pv]) if pv is not None else None)
        it.update(dims=dims, first_turn=pv is None)
        it['winnable'] = (tr and p['r_eq_gold'] and not p['w_eq_gold']) or (tw and p['w_eq_gold'] and not p['r_eq_gold'])
    items.append(it)

# ------------------------------------------------------------------ A 范围账
sc = [x for x in items if x['scope']]
n1 = [x for x in sc if x['dec'] and x['tr']]
n2 = [x for x in sc if x['dec'] and x['tw']]
print(f'【A 部署范围:胜出簇 ≤3 票 · X 团间】成对 {len(sc)} | 找到区分实例 {sum(x["found"] for x in sc)} | '
      f'对错不同 {len(n1) + len(n2)}(异议方对 {len(n1)} / 数票对 {len(n2)})')
f1 = [x for x in n1 if x['found']]; f2 = [x for x in n2 if x['found']]
u1 = [x for x in n1 if not x['found']]
print(f'  异议方对 {len(n1)}:找到实例 {len(f1)}(其中实例上"对的一方与 gold 一致" {sum(x["winnable"] for x in f1)})'
      f' | 找不到实例 {len(u1)}')
print(f'    V1:改判(赢){sum(x["switch"] for x in f1)} / 两序一致保持(漏){sum(x["keep"] for x in f1)} / '
      f'无裁决或两序不一 {sum(not x["switch"] and not x["keep"] for x in f1)}')
print(f'  数票对 {len(n2)}:找到实例 {len(f2)}(可判 {sum(x["winnable"] for x in f2)})')
print(f'    V1:改判(输){sum(x["switch"] for x in f2)} / 保持 {sum(x["keep"] for x in f2)} / '
      f'无裁决或两序不一 {sum(not x["switch"] and not x["keep"] for x in f2)}')
v1_net = sum(x['switch'] for x in f1) - sum(x['switch'] for x in f2)
perf = sum(x['winnable'] for x in f1) - sum(x['switch'] and False for x in f2)
print(f'  净值(轮):V1 {v1_net:+d} | 完美核验器(找到实例的对)+{sum(x["winnable"] for x in f1)} | '
      f'再加上找不到实例的 {len(u1)} 对 = 两团 oracle +{len(n1)}(1 轮 = {100 / NT:.3f}pp)')
miss = [x for x in f1 if x['winnable'] and not x['switch']]
print(f'  V1 到完美核验器的缺口 {sum(x["winnable"] for x in f1) - v1_net} 轮 = 漏改 {sum(x["keep"] for x in miss)} + '
      f'无裁决漏改 {sum(x["noverdict"] for x in miss)} + 两序不一漏改 {sum(not x["keep"] and not x["noverdict"] for x in miss)}'
      f' + 错改 {sum(x["switch"] for x in f2)} + 可判外改对的抵扣 {-sum(x["switch"] and not x["winnable"] for x in f1)}')

# ------------------------------------------------------------------ B 错误画像
D = [x for x in items if x['found'] and x['dec']]


def prof(title, groups):
    print(f'\n  {title}')
    print('    分组 | 决定性对 | 异议方对 n / TPR | 数票对 n / FPR | 均衡判准 | 无裁决')
    for name, rr in groups:
        if not rr:
            continue
        dr = [x for x in rr if x['tr']]; vr = [x for x in rr if x['tw']]
        tpr = 100 * np.mean([x['switch'] for x in dr]) if dr else float('nan')
        fpr = 100 * np.mean([x['switch'] for x in vr]) if vr else float('nan')
        bal = (tpr + 100 - fpr) / 2 if dr and vr else float('nan')
        print(f'    {name} | {len(rr)} | {len(dr)} / {tpr:.0f}% | {len(vr)} / {fpr:.0f}% | {bal:.0f}% | {sum(x["noverdict"] for x in rr)}')


print(f'\n【B V1 错误画像:全部 X 团间决定性对(找到实例)n={len(D)}】')
prof('全体', [('全部', D), ('部署范围内(≤3 票)', [x for x in D if x['scope']]), ('范围外(4–5 票)', [x for x in D if not x['scope']])])
dim_names = ['投影差异', '新增条件差异', '集合/嵌套差异', '聚合/分组差异', '表/连接差异', '排序限量差异', 'DISTINCT 差异',
             '继承差异', '取值差异', '解析失败', '维度外的写法差异']
prof('分歧维度(可多选)', [(d, [x for x in D if d in x['dims']]) for d in dim_names])
prof('只差投影 / 投影+其他 / 不含投影', [('只差投影', [x for x in D if x['dims'] == ['投影差异']]),
                                    ('投影+其他', [x for x in D if '投影差异' in x['dims'] and len(x['dims']) > 1]),
                                    ('不含投影', [x for x in D if '投影差异' not in x['dims']])])
prof('结果形态', [('一侧空结果', [x for x in D if min(x['w_rows'], x['r_rows']) == 0]),
               ('两侧非空·列数不同', [x for x in D if min(x['w_rows'], x['r_rows']) > 0 and x['w_cols'] != x['r_cols']]),
               ('两侧非空·列数相同', [x for x in D if min(x['w_rows'], x['r_rows']) > 0 and x['w_cols'] == x['r_cols']])])
prof('实例总行数', [('≤2', [x for x in D if x['inst_rows'] <= 2]), ('3–4', [x for x in D if 3 <= x['inst_rows'] <= 4]),
                ('≥5', [x for x in D if x['inst_rows'] >= 5])])
prof('外键 / 轮次 / 可判', [('违反外键', [x for x in D if x['fk']]), ('不违反外键', [x for x in D if not x['fk']]),
                      ('首轮', [x for x in D if x['first_turn']]), ('后续轮', [x for x in D if not x['first_turn']]),
                      ('实例上可判(对的一方与 gold 一致)', [x for x in D if x['winnable']]),
                      ('实例上不可判', [x for x in D if not x['winnable']])])

# ------------------------------------------------------------------ C 顺序偏置 / 无裁决
V = [x for x in items if x['found'] and not x['noverdict']]
print(f'\n【C】有两序裁决的 X 团间成对 {len(V)}:第一序答 A {100 * np.mean([x["o1"] == "A" for x in V]):.0f}% / '
      f'第二序答 A {100 * np.mean([x["o2"] == "A" for x in V]):.0f}%(A 在第一序 = 数票代表,第二序 = 异议方)'
      f' | 两序一致 {100 * np.mean([x["switch"] or x["keep"] for x in V]):.1f}%')
F = [x for x in items if x['found']]
print(f'  无裁决 {sum(x["noverdict"] for x in F)}/{len(F)};其中决定性 {sum(x["noverdict"] and x["dec"] for x in F)},'
      f'部署范围内决定性 {sum(x["noverdict"] and x["dec"] and x["scope"] for x in F)}')
json.dump([{k: v for k, v in x.items()} for x in items], open(os.path.join(HERE, 'stage0_items.json'), 'w'),
          ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
