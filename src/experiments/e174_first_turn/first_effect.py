#!/usr/bin/env python3
"""e174-B:首轮对后续轮的因果影响。全加形状(e160d_shape)与只追问形状(e170bd_shapefollow)追问轮提示词相同,
只差首轮是否加形状 ⇒ 两者追问轮差异 = 首轮改写(经历史)的效应。按"首轮 SQL 是否被改写"分对话统计追问轮 TS,
并对被改写的首轮做结构差分类(投影 / 条件 / 表 / 分组 / 排序)。train 用 e160_shape vs e170b_shapefollow 复核。"""
import json, os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror', 'src/experiments/e167_band_anatomy', 'src/experiments/e163_first_error']
import anatomy as A
import flip_band as F
from band import diff


def run(split, full, fol):
    if split == 'dev':
        F.VARIANTS = {'full': ('x', 'e057首轮池', full), 'fol': ('x', 'e057首轮池', fol)}
        keys, OK, SIG, FORM, _ = F.load_dev()
        CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
        t_of = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
        S = {v: {k: CH[rn]['sql'].get(str(t_of[k]), '') for k in keys} for v, rn in (('full', full), ('fol', fol))}
    else:
        F.VARIANTS = {'full': (full, 'e057首轮池', None), 'fol': (fol, 'e057首轮池', None)}
        keys, OK, SIG, FORM = F.load_train()
        S = {}
        for v, rn in (('full', full), ('fol', fol)):
            S[v] = {}
            for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
                t = json.loads(l); S[v][(str(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
    by = defaultdict(list)
    for k in keys: by[k[0]].append(k)
    c = defaultdict(Counter); comp = Counter()
    for did, ks in by.items():
        k0 = (did, 0)
        if k0 not in S['full']: continue
        changed = SIG[('full', k0)] != SIG[('fol', k0)] or S['full'][k0].strip() != S['fol'][k0].strip()
        g = '首轮被改写' if changed else '首轮未改写'
        if changed:
            for x in diff(S['fol'][k0], S['full'][k0]): comp[x] += 1
            c[g]['首轮 对→错'] += OK[('fol', k0)] and not OK[('full', k0)]; c[g]['首轮 错→对'] += OK[('full', k0)] and not OK[('fol', k0)]
        c[g]['对话'] += 1
        for k in ks:
            if k[1] == 0: continue
            c[g]['追问'] += 1; c[g]['full对'] += OK[('full', k)]; c[g]['fol对'] += OK[('fol', k)]
    print(f'\n## {split}:{full} vs {fol}')
    for g in ('首轮被改写', '首轮未改写'):
        x = c[g]
        print(f'  {g}:对话 {x["对话"]},追问轮 {x["追问"]};追问 TS 全加形状 {100*x["full对"]/max(x["追问"],1):.2f} vs 只追问形状 {100*x["fol对"]/max(x["追问"],1):.2f}'
              f'(差 {x["full对"]-x["fol对"]:+d} 轮)' + (f';首轮本身 错→对 {x["首轮 错→对"]} / 对→错 {x["首轮 对→错"]}' if g == '首轮被改写' else ''))
    print('  被改写首轮的结构差:' + ' / '.join(f'{a} {b}' for a, b in comp.most_common()))


run('dev', 'e160d_shape', 'e170bd_shapefollow')
run('train', 'e160_shape', 'e170b_shapefollow')
