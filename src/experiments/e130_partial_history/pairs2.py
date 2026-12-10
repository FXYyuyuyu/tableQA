#!/usr/bin/env python3
"""e129 单链配对:每条改造版 vs 它自己的原版(同口径 R1/R2+test-suite)。"""
import json
from collections import defaultdict
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
DLG = defaultdict(list)
for t, r in enumerate(R): DLG[str(r['dialog_id'])].append(t)
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
PAIRS = [('e057首轮池·保留最近一轮', 'e120_e057_fp_embed', 'e130a_e057fp_keeplast1'),
         ('e057首轮池·推理截断400', 'e120_e057_fp_embed', 'e130d_e057fp_think400'),
         ('e057首轮池·整段去think(e129)', 'e120_e057_fp_embed', 'e129b_e057fp_nothinkhist'),
         ('e020·保留最近一轮', 'e121b_e020_local', 'e130b_e020_keeplast1'),
         ('e020·推理截断400', 'e121b_e020_local', 'e130e_e020_think400'),
         ('e020·整段去think(e129)', 'e121b_e020_local', 'e129i_e020_nothinkhist'),
         ('e055·保留最近一轮', 'e115c_e055_local', 'e130c_e055_keeplast1'),
         ('e055·整段去think(e129)', 'e115c_e055_local', 'e129e_e055_nothinkhist')]
IDX = {'全量': list(range(N)), '首轮': [t for t in range(N) if R[t]['turn_id'] == 0],
       '追问轮': [t for t in range(N) if R[t]['turn_id'] > 0],
       '轮1': [t for t in range(N) if R[t]['turn_id'] == 1], '轮2': [t for t in range(N) if R[t]['turn_id'] == 2],
       '轮3+': [t for t in range(N) if R[t]['turn_id'] >= 3]}
im = lambda k: 100 * sum(all(ts(k, t) for t in v) for v in DLG.values()) / len(DLG)
print(f'{"对照":<24}{"全量":>16}{"首轮":>9}{"追问轮":>10}{"轮1":>8}{"轮2":>8}{"轮3+":>8}{"IM-TS":>16}{"追问McNemar":>12}')
for nm, a, b in PAIRS:
    row = []
    for key in ('全量', '首轮', '追问轮', '轮1', '轮2', '轮3+'):
        v = IDX[key]; x = 100 * sum(ts(a, t) for t in v) / len(v); y = 100 * sum(ts(b, t) for t in v) / len(v)
        row.append((x, y))
    f = IDX['追问轮']
    w = sum(1 for t in f if ts(b, t) and not ts(a, t)); l = sum(1 for t in f if ts(a, t) and not ts(b, t))
    chi = (abs(w - l) - 1) ** 2 / max(w + l, 1)
    ia, ib = im(a), im(b)
    print(f'{nm:<26}{row[0][0]:6.2f}→{row[0][1]:6.2f}({row[0][1]-row[0][0]:+5.2f})'
          + ''.join(f'{r[1]-r[0]:>+8.2f}' for r in row[1:])
          + f'   {ia:5.2f}→{ib:5.2f}({ib-ia:+5.2f})' + f'   {w}/{l} χ²={chi:.2f}')
