#!/usr/bin/env python3
"""e213 候选链的明确选择目标(用户第 2 点):只看争议轮(T1 池胜出票 ≤6,推理时可观测)。
救援率 = 多数派答错时该链答对;拖累率 = 多数派答对时该链答错;另报争议轮准确率、全体单链。train 官方口径;各链对 T1 池(不含自身)的多数派比较。"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks', 'src/experiments/e193_baserate']
import j5 as J
import labels as LB

LIB = ['e214_a7_lesson', 'e147_e055fp', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e147_e007', 'e147_chainrw_v2', 'e147_compedit',
       'e179_opfirst_a7', 'e178_opfirst_a5', 'e178_opfirst_a5i', 'e179_opfirst_a6', 'e179_opfirst_a6b', 'e177_opfirst_a4', 'e176_opfirst_a3',
       'e175_opsfirst', 'e160_shape', 'e160_both', 'e167_shape_chainrw', 'e172_poolshape', 'e201_stcomp', 'e206_stcomp3_fix', 'e200_resfirst',
       'e208_e170_lesson', 'e209_e055fp_lesson', 'e209_compedit_lesson', 'e211_e055fp_v2nosteps']
POOLN = {'e147_e055fp': 'e055首轮池', 'e147_plan2': '两步规划', 'e147_edit': '编辑式', 'e170_shapefirst_vhfollow': 'O·e170槽', 'e147_e005': 'e005',
         'e147_e007': 'e007', 'e147_chainrw_v2': '链式改写v2', 'e147_compedit': '编辑词表'}


def main():
    d = J.build('train'); keys = d['keys']; P = d['P']
    fn = 'src/experiments/e193_baserate/nd_labels_train.json'; ND = json.load(open(fn))
    miss = [r for r in LIB if r not in POOLN and f'{r}|0|0' not in ND]
    if miss: ND.update(LB.build('train', miss)); json.dump(ND, open(fn, 'w'))
    lab = lambda r, k: ND[f'{POOLN.get(r, r)}|{k[0]}|{k[1]}'] if r in POOLN else ND[f'{r}|{k[0]}|{k[1]}']
    def maj(k):
        g = defaultdict(list)
        for n in P:
            if d['SIG'][(n, k)] is not None: g[d['SIG'][(n, k)]].append(n)
        if not g: return None, 0
        b = max(g, key=lambda s: (len(g[s]), -min(P.index(x) for x in g[s])))
        return d['lab'](max(g[b], key=lambda x: (d['FORM'][(x, k)], -P.index(x))), k), len(g[b])
    M = {k: maj(k) for k in keys}
    C = [k for k in keys if M[k][1] <= 6]
    MW = [k for k in C if not M[k][0]]; MR = [k for k in C if M[k][0]]
    print(f'争议轮 {len(C)}({100*len(C)/len(keys):.0f}%):多数派答错 {len(MW)} / 答对 {len(MR)}')
    print(f'{"链":<26}{"单链":>7}{"争议轮准确":>10}{"救援率":>8}{"拖累率":>8}{"救援-拖累(轮)":>14}')
    rows = []
    for r in LIB:
        try:
            a = 100 * np.mean([lab(r, k) for k in keys]); ac = 100 * np.mean([lab(r, k) for k in C])
            rs = sum(lab(r, k) for k in MW); hm = sum(not lab(r, k) for k in MR)
        except KeyError:
            continue
        rows.append((r, a, ac, 100 * rs / len(MW), 100 * hm / len(MR), rs - hm))
    for r, a, ac, rs, hm, net in sorted(rows, key=lambda x: -x[5]):
        print(f'{r:<26}{a:>7.1f}{ac:>10.1f}{rs:>8.1f}{hm:>8.1f}{net:>14}')


if __name__ == '__main__':
    main()
