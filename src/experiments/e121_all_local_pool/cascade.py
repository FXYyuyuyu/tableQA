#!/usr/bin/env python3
"""Q2:首轮变对之后,后续轮跟着变对了多少?(首轮池只改首轮提示词,后续轮的变化 = 纯级联效应)"""
import json, sys
from collections import defaultdict
S = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad'
CH = json.load(open(f'{S}/e115/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
DLG = defaultdict(list)
for t, r in enumerate(R): DLG[str(r['dialog_id'])].append(t)
for k in DLG: DLG[k].sort(key=lambda t: R[t]['turn_id'])
CHS = [('e055 词面k6', 'e115c_e055_local', 'e115b_first_pool_form'), ('e054 词面k4', 'e115g_e054_local', 'e115d_e054_fp'),
       ('e056 词面k8', 'e115h_e056_local', 'e115e_e056_fp'), ('e057 向量k6', 'e115i_e057_local', 'e120_e057_fp_embed'),
       ('e020 同构k2', 'e121b_e020_local', 'e121a_e020_fp')]
ts = lambda n, t: bool(CH[n]['ts'].get(str(t), False))
F0 = [t for t in range(N) if R[t]['turn_id'] == 0]; FF = [t for t in range(N) if R[t]['turn_id'] > 0]
print(f'{"通道":<13}{"首轮 原版→池版":>18}{"追问轮 原版→池版":>20}{"深度1":>9}{"深度2":>9}{"深度3+":>9}')
for nm, a, b in CHS:
    f0 = (100*sum(ts(a,t) for t in F0)/len(F0), 100*sum(ts(b,t) for t in F0)/len(F0))
    ff = (100*sum(ts(a,t) for t in FF)/len(FF), 100*sum(ts(b,t) for t in FF)/len(FF))
    dd = []
    for d in (1, 2, 3):
        idx = [t for t in range(N) if (R[t]['turn_id'] == d if d < 3 else R[t]['turn_id'] >= 3)]
        dd.append(100*sum(ts(b,t) for t in idx)/len(idx) - 100*sum(ts(a,t) for t in idx)/len(idx))
    print(f'{nm:<15}{f0[0]:6.2f}→{f0[1]:6.2f}({f0[1]-f0[0]:+5.2f}) {ff[0]:6.2f}→{ff[1]:6.2f}({ff[1]-ff[0]:+5.2f})'
          + ''.join(f'{x:>+9.2f}' for x in dd))

print('\n=== 级联转化率:首轮翻对/翻错的对话,其后续轮发生了什么 ===')
print(f'{"通道":<13}{"首轮✗→✓对话":>13}{"其后续轮✗→✓":>13}{"✓→✗":>7}{"净":>7}{"转化率":>9}   {"首轮✓→✗对话":>13}{"后续净":>8}')
for nm, a, b in CHS:
    up = dn = 0; stat = {}
    for tag, cond in (('up', lambda t: not ts(a,t) and ts(b,t)), ('dn', lambda t: ts(a,t) and not ts(b,t))):
        dl = [k for k, v in DLG.items() if cond(v[0])]
        g = l = nturn = 0
        for k in dl:
            for t in DLG[k][1:]:
                nturn += 1
                if not ts(a,t) and ts(b,t): g += 1
                elif ts(a,t) and not ts(b,t): l += 1
        stat[tag] = (len(dl), g, l, nturn)
    (nu, gu, lu, tu), (nd, gd, ld, td) = stat['up'], stat['dn']
    print(f'{nm:<15}{nu:>13}{gu:>13}{lu:>7}{gu-lu:>+7}{100*(gu-lu)/max(tu,1):>8.1f}%   {nd:>13}{gd-ld:>+8}')

print('\n=== 条件正确率:后续轮 | 首轮是否正确(同一版本内)===')
print(f'{"通道":<13}{"原版:首轮对":>12}{"首轮错":>9}{"差":>7}   {"池版:首轮对":>12}{"首轮错":>9}{"差":>7}')
for nm, a, b in CHS:
    row = []
    for n in (a, b):
        ok = [t for k, v in DLG.items() if ts(n, v[0]) for t in v[1:]]
        bad = [t for k, v in DLG.items() if not ts(n, v[0]) for t in v[1:]]
        row += [100*sum(ts(n,t) for t in ok)/len(ok), 100*sum(ts(n,t) for t in bad)/len(bad)]
    print(f'{nm:<15}{row[0]:>12.2f}{row[1]:>9.2f}{row[0]-row[1]:>+7.2f}   {row[2]:>12.2f}{row[3]:>9.2f}{row[2]-row[3]:>+7.2f}')
