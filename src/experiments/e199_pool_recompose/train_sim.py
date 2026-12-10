#!/usr/bin/env python3
"""e199 池子重组(用户第 1 点):每种程式最多保留一个配置变体,删去同程式冗余槽,或用 A 系列替换。train 简化数票,官方口径标签(e193)。
程式:S 结构化(think:e055fp / e170;no-think:e005 / e007)、规划 plan2、编辑 edit、链式改写 chainrw、编辑词表 compedit、先定操作 A7。
报每个组合:QM / IM、对 e170 池的赢 / 输、各库折净、pass@k、平均簇数。"""
import json, os, random, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate']
from upper import load
from transform_probe import run, canon
import anatomy as A

EXTRA = {'A7': 'e179_opfirst_a7', 'SC': 'e201_stcomp', 'RF': 'e200_resfirst', 'SB': 'e201b_stcomp'}
POOLS0 = {
    'e170 现役(8)': ['e055首轮池', '两步规划', '编辑式', 'O·e170槽', 'e005', 'e007', '链式改写v2', '编辑词表'],
    'T1 A7 换 e007(8)': ['e055首轮池', '两步规划', '编辑式', 'O·e170槽', 'e005', 'A7', '链式改写v2', '编辑词表'],
    'R6a e170+规划+编辑+链改+词表+A7': ['O·e170槽', '两步规划', '编辑式', '链式改写v2', '编辑词表', 'A7'],
    'R6b e055+规划+编辑+链改+词表+A7': ['e055首轮池', '两步规划', '编辑式', '链式改写v2', '编辑词表', 'A7'],
    'R7a R6a+e005(no-think)': ['O·e170槽', 'e005', '两步规划', '编辑式', '链式改写v2', '编辑词表', 'A7'],
    'R7b R6b+e005(no-think)': ['e055首轮池', 'e005', '两步规划', '编辑式', '链式改写v2', '编辑词表', 'A7'],
    'R5 e170+规划+编辑+链改+A7': ['O·e170槽', '两步规划', '编辑式', '链式改写v2', 'A7'],
    'R6c 删 e005/e007(无 A7)': ['e055首轮池', '两步规划', '编辑式', 'O·e170槽', '链式改写v2', '编辑词表'],
    'R7c 删 e007 + A7 换 e005': ['e055首轮池', '两步规划', '编辑式', 'O·e170槽', 'A7', '链式改写v2', '编辑词表'],
}


BASE8 = ['e055首轮池', '两步规划', '编辑式', 'O·e170槽', 'e005', 'e007', '链式改写v2', '编辑词表']
POOLS = {'e170 现役(8)': BASE8,
         'T1 A7 换 e007(8)': ['e055首轮池', '两步规划', '编辑式', 'O·e170槽', 'e005', 'A7', '链式改写v2', '编辑词表'],
         '+SC 第 9 条': BASE8 + ['SC'], '+RF 第 9 条': BASE8 + ['RF'],
         'SC 换 e005(8)': ['e055首轮池', '两步规划', '编辑式', 'O·e170槽', 'SC', 'e007', '链式改写v2', '编辑词表'],
         'SC 换 e007(8)': ['e055首轮池', '两步规划', '编辑式', 'O·e170槽', 'e005', 'SC', '链式改写v2', '编辑词表'],
         'T1 + SC 第 9 条': ['e055首轮池', '两步规划', '编辑式', 'O·e170槽', 'e005', 'A7', '链式改写v2', '编辑词表', 'SC'],
         'T1 + SC 换 编辑词表(8)': ['e055首轮池', '两步规划', '编辑式', 'O·e170槽', 'e005', 'A7', '链式改写v2', 'SC'],
         'T1 + SC 换 e055(8)': ['SC', '两步规划', '编辑式', 'O·e170槽', 'e005', 'A7', '链式改写v2', '编辑词表'],
         '+SC +RF(10)': BASE8 + ['SC', 'RF'],
         'T1 + SB(v2)第 9 条': ['e055首轮池', '两步规划', '编辑式', 'O·e170槽', 'e005', 'A7', '链式改写v2', '编辑词表', 'SB'],
         'SB(v2)换 e005(8)': ['e055首轮池', '两步规划', '编辑式', 'O·e170槽', 'SB', 'e007', '链式改写v2', '编辑词表']}


def main():
    keys, OK, SIG, FORM, META, SQ, pool = load('train')
    ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
    for nm, r in EXTRA.items():
        for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); k = (str(t['dialog_id']), int(t['turn_id']))
            if k in META: SQ[(nm, k)] = (t['pred_sql'] or '').strip()
        jobs = sorted({(SQ[(nm, k)], META[k]['db']) for k in keys})
        with ProcessPoolExecutor(max_workers=24) as ex: CAN = {a: (canon(x) if x is not None else None) for a, x in ex.map(run, jobs, chunksize=64)}
        for k in keys:
            SIG[(nm, k)] = CAN.get((SQ[(nm, k)], META[k]['db'])); FORM[(nm, k)] = float(A.E.SIGN @ A.E.form(SQ[(nm, k)]))
            ND[f'{nm}|{k[0]}|{k[1]}'] = ND[f'{r}|{k[0]}|{k[1]}']
    lab = lambda n, k: ND[f'{n}|{k[0]}|{k[1]}']
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    dbs = sorted({META[k]['db'] for k in keys}); rng = random.Random(0); rng.shuffle(dbs); fold = {db: i % 5 for i, db in enumerate(dbs)}

    def vote(P, k):
        g = defaultdict(list)
        for n in P:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if not g: return lab(P[0], k), 0
        b = max(g, key=lambda s: (len(g[s]), -min(P.index(x) for x in g[s])))
        return lab(max(g[b], key=lambda x: (FORM[(x, k)], -P.index(x))), k), len(g)
    base = {k: vote(POOLS['e170 现役(8)'], k)[0] for k in keys}
    print(f'{"组合":<34}{"条数":>4}{"QM":>8}{"IM":>8}{"赢":>5}{"输":>5}{"各折净":>20}{"pass@k":>8}{"簇数":>6}')
    for name, P in POOLS.items():
        r = {k: vote(P, k) for k in keys}; v = {k: r[k][0] for k in keys}
        q = 100 * np.mean(list(v.values())); im = 100 * np.mean([all(v[k] for k in ks) for ks in D.values()])
        w = sum(v[k] and not base[k] for k in keys); l = sum(base[k] and not v[k] for k in keys)
        fn = [0] * 5
        for k in keys: fn[fold[META[k]['db']]] += (v[k] and not base[k]) - (base[k] and not v[k])
        orc = 100 * np.mean([any(lab(n, k) for n in P) for k in keys]); ncl = np.mean([r[k][1] for k in keys])
        print(f'{name:<34}{len(P):>4}{q:>8.2f}{im:>8.2f}{w:>5}{l:>5}{100*w/max(w+l,1):>5.0f}%{str(fn):>20}{orc:>8.2f}{ncl:>6.2f}')


if __name__ == '__main__':
    main()
