#!/usr/bin/env python3
"""e263:部署栈 X 提交逐轮 e241 vs e263 —— 输 / 赢的轮里 8 链候选是否改变、被换掉的 3 槽是否改变、简化数票是否同向。"""
import json, os, re, sys
from collections import Counter, defaultdict
O = sys.argv[1]
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
fails = lambda p: {tuple(map(int, m)) for m in re.findall(r'EX fail\nid: (\d+)-(\d+)', open(p).read())}
fa, fb = fails(f'{O}/dev_ts_e241_X.txt'), fails(f'{O}/dev_ts_e263_X.txt')
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
A = ['e241_e215d_e055fp_lessonfirst', 'e241_e139_plan2', 'e241_e139_edit', 'e241_e224d_e170_fix', 'e241_e139_e005', 'e241_e179d_opfirst_a7', 'e241_e142_chainrw_bankv2', 'e241_e224d_compedit_fix']
B = ['e263_e215d_e055fp_lessonfirst', 'e263_e139_plan2', 'e263_e139_edit', 'e263_e263_own_e224d_e170_fix', 'e263_e263_own_e139_e005', 'e263_e179d_opfirst_a7', 'e263_e142_chainrw_bankv2', 'e263_e263_own_e224d_compedit_fix']
keys = [(int(r['dialog_id']), r['turn_id']) for r in R]
lose = [q for q, k in enumerate(keys) if k not in fa and k in fb]; win = [q for q, k in enumerate(keys) if k in fa and k not in fb]
print(f'X 提交:e241 对→e263 错 {len(lose)},错→对 {len(win)}')
for nm, S in (('输', lose), ('赢', win)):
    c = Counter()
    for q in S:
        same_all = all(CH[a]['sql'].get(str(q)) == CH[b]['sql'].get(str(q)) for a, b in zip(A, B))
        same_kept = all(CH[a]['sql'].get(str(q)) == CH[b]['sql'].get(str(q)) for i, (a, b) in enumerate(zip(A, B)) if i not in (3, 4, 7))
        c['8 链候选全同' if same_all else ('仅换掉的 3 槽变' if same_kept else '保留的 5 槽也变')] += 1
        c[f'轮 {min(keys[q][1], 3) + 1}'] += 1
    print(f'  {nm}:', dict(c))
dl = Counter(keys[q][0] for q in lose); print('  输的轮所在对话数', len(dl), '最多', dl.most_common(5))
# 正确槽数(chan_eval ts)在输 / 赢轮的变化
ts = lambda runs, q: sum(int(CH[r]['ts'].get(str(q), 0)) for r in runs)
for nm, S in (('输', lose), ('赢', win)):
    print(f'  {nm}:正确槽数 e241→e263', Counter((ts(A, q), ts(B, q)) for q in S).most_common(12))
pa = [l.rstrip('\n') for l in open(f'{O}/pred_e241_X.sql')]; pb = [l.rstrip('\n') for l in open(f'{O}/pred_e263_X.sql')]
pa = [l for l in pa if l]; pb = [l for l in pb if l]
print('  预测行数', len(pa), len(pb), len(R))
c = Counter()
for q in lose:
    sa, sb = pa[q], pb[q]
    inA = [i for i, r in enumerate(A) if CH[r]['sql'].get(str(q)) == sa]; inB = [i for i, r in enumerate(B) if CH[r]['sql'].get(str(q)) == sb]
    c['e263 提交来自换掉的槽' if inB and all(i in (3, 4, 7) for i in inB) else 'e263 提交来自保留槽' if inB else 'e263 提交不在候选原文(经修复/路由)'] += 1
print('  输轮 e263 提交来源:', dict(c))
