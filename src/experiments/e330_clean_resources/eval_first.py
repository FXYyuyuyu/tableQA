#!/usr/bin/env python3
"""e330 步骤 5:首轮变体(train 镜像,TS 口径 e278 测试库)。每个变体:首轮 TS、对"无经验"与"全库经验"的赢/输;对无经验的翻动按差异类拆成习惯类(投影/排序/重数)与语义类。"""
import os, sys, importlib.util as iu
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO); os.environ['UNCAST'] = '1'
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e278_train_testsuite', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from slot_swap import labeled
sp = iu.spec_from_file_location('h327', 'src/experiments/e327_cosql_followup_gen/headroom.py'); H = iu.module_from_spec(sp); sp.loader.exec_module(H)
CONV = {'投影', '排序', '重数'}
V = sys.argv[1:] or ['none', 'full', 'conv', 'sem', 'none_sv', 'full_sv']
for ds in os.environ.get('DSS', 'sparc cosql').split():   # 未跑完的数据集别进缓存
    R = {}
    for v in V:
        rn = f'e330{ds[0]}_{v}'
        if not os.path.exists(f'src/runs/{rn}/traces.jsonl'): continue
        R[v] = {(t['did'], t['tid']): t for t in labeled(ds, [rn] * 8, 'e330_' + rn) if t['tid'] == 0}
    keys = sorted(set.intersection(*[set(x) for x in R.values()]))
    print(f'===== {ds} 首轮 {len(keys)}')
    for v, X in R.items():
        ok = lambda Y, k: Y[k]['cands'][0]['ok']
        line = f'  {v:8s} {100*sum(ok(X, k) for k in keys)/len(keys):6.2f}'
        for ref in ('none', 'full'):
            if ref in R and ref != v:
                w = sum(ok(X, k) and not ok(R[ref], k) for k in keys); l = sum(ok(R[ref], k) and not ok(X, k) for k in keys)
                line += f' | 对{ref} {w}/{l}'
        if v != 'none' and 'none' in R:
            c = Counter()
            for k in keys:
                a, b = ok(R['none'], k), ok(X, k)
                if a == b: continue
                wrong = (R['none'] if b else X)[k]['cands'][0]['sql']; ty = '习惯' if set(H.kind(wrong, X[k]['gold'])) <= CONV else '语义'
                c[ty + ('赢' if b else '输')] += 1
            line += f" | 对无经验 习惯 {c['习惯赢']}/{c['习惯输']} 语义 {c['语义赢']}/{c['语义输']}"
        print(line, flush=True)
