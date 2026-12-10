#!/usr/bin/env python3
"""e187 评测:模型对问句的回答 vs gold SQL 特征的一致率(全部轮 / 争议轮),以及用回答淘汰不符组的模拟(简化数票,e170 池)。
用法:python evaluate.py <mode>(nothink / think)"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate']
from upper import feats, load

YN = {'yes': 'yes', 'no': 'no'}
MAP2 = {'stat': ('stat', YN), 'count': ('count', YN), 'per_group': ('per_group', YN),
        'rows': ('limit', {'all': 'none', 'top1': '1', 'topk': 'k'}),
        'order': ('order', {'none': 'none', 'ascending': 'asc', 'descending': 'desc'}),
        'show': ('proj', {'all_info': 'star', 'specific': 'cols'})}
MAP = {'form': ('form', {'list': 'list', 'count': 'count', 'single_value': 'value', 'per_group': 'per_group'}),
       'rows': ('limit', {'all': 'none', 'top1': '1', 'topk': 'k'}),
       'order': ('order', {'none': 'none', 'ascending': 'asc', 'descending': 'desc'}),
       'show': ('proj', {'all_info': 'star', 'specific': 'cols'})}


def answers(split, mode):
    A = {}
    v2 = mode.endswith('_v2'); M = MAP2 if v2 else MAP
    for l in open(f'src/experiments/e187_answer_type/answers_{split}_{mode}.jsonl', encoding='utf-8'):
        t = json.loads(l); a = t['ans'] or {}
        A[(t['key'][0], int(t['key'][1]))] = {f: M[q][1].get(str(a.get(q, '')).strip().lower()) for q, (f, _) in M.items()}
    return A


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'nothink'
    splits = sys.argv[2].split(',') if len(sys.argv) > 2 else ['train', 'dev']
    v2 = mode.endswith('_v2')
    FE = ['stat', 'count', 'per_group', 'limit', 'order', 'proj'] if v2 else ['form', 'limit', 'order', 'proj']
    SUBS = ([['stat'], ['count'], ['per_group'], ['stat', 'count'], ['stat', 'count', 'per_group'], ['stat', 'count', 'per_group', 'limit'],
             ['limit'], ['order'], ['proj']] if v2 else
            [['form'], ['proj'], ['limit'], ['order'], ['form', 'limit'], ['form', 'limit', 'order'], ['form', 'proj'], ['form', 'limit', 'order', 'proj']])
    for split in splits:
        keys, OK, SIG, FORM, META, SQ, pool = load(split)
        AN = answers(split, mode)
        def groups(k):
            g = defaultdict(list)
            for n in pool:
                if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
            return g
        rep = lambda g, s, k: max(g[s], key=lambda n: (FORM[(n, k)], -pool.index(n)))
        cont = [k for k in keys if len(groups(k)) >= 2]
        print(f'\n######## {split}({mode}):回答 {len(AN)} / {len(keys)} 轮;争议轮 {len(cont)}')
        for f in FE:
            for name, ks in (('全部轮', keys), ('争议轮', cont)):
                c = Counter()
                for k in ks:
                    gf = feats(META[k]['gold']); a = AN.get(k, {}).get(f)
                    if gf is None: continue
                    if a is None: c['不确定'] += 1; continue
                    c['n'] += 1; c['对'] += a == gf[f]
                print(f'   {f:<6}{name}:一致 {100*c["对"]/max(c["n"],1):5.1f}%(n={c["n"]},不确定 {c["不确定"]})', end='')
            print()
        cf = FE[0]
        cm = Counter((feats(META[k]['gold'])[cf], AN.get(k, {}).get(cf)) for k in keys if feats(META[k]['gold']))
        print(f'   {cf} 混淆(gold → 模型):' + ' / '.join(f'{a}→{b} {v}' for (a, b), v in sorted(cm.items(), key=lambda x: -x[1])[:10]))
        base = {}
        for k in keys:
            g = groups(k)
            if not g: base[k] = OK[(pool[0], k)]; continue
            w = max(g, key=lambda s: (len(g[s]), -min(pool.index(n) for n in g[s]))); base[k] = OK[(rep(g, w, k), k)]
        for subset in SUBS:
            for gmax in (1, 2, 8):
                w = l = fire = 0
                for k in cont:
                    g = groups(k)
                    order_ = sorted(g, key=lambda s: (-len(g[s]), min(pool.index(n) for n in g[s])))
                    win = order_[0]; a = AN.get(k, {})
                    sub = [f for f in subset if a.get(f) is not None]
                    if not sub: continue
                    fw = feats(SQ[(rep(g, win, k), k)])
                    if fw is None or all(fw[f] == a[f] for f in sub): continue
                    alts = [s for s in order_[1:] if len(g[win]) - len(g[s]) <= gmax and feats(SQ[(rep(g, s, k), k)])
                            and all(feats(SQ[(rep(g, s, k), k)])[f] == a[f] for f in sub)]
                    if not alts: continue
                    fire += 1; new = OK[(rep(g, alts[0], k), k)]
                    w += new and not base[k]; l += base[k] and not new
                print(f'   模型回答·{"+".join(subset):<24} 票差≤{gmax}:开火 {fire:>3} 改对 {w:>3} / 改错 {l:>3}  净 {w-l:+d}({100*(w-l)/len(keys):+.2f}pp)')


if __name__ == '__main__':
    main()
