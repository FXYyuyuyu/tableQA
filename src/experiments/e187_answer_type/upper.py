#!/usr/bin/env python3
"""e187 上界(零 GPU):"从问句单独抽取答案类型,再与竞争组比对"(用户第 5 点)。
答案类型特征(AST):form ∈ {count, value, per_group, list};limit ∈ {none, 1, k};order ∈ {none, asc, desc};proj ∈ {star, cols}。
上界 = 用 gold SQL 的特征当作"模型对问句的完美回答";只在有分歧、票差 ≤ g 的轮介入:淘汰与之不符的簇,在剩余簇里按票数选。
报:各特征上"正解簇 vs 胜出错簇"不同的比例;按特征子集的模拟赢/输(train / dev,e170 池)。"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band', 'src/experiments/e147_train_mirror',
                'src/experiments/e184_sync_gate']
import anatomy as A
import flip_band as F
from diag import ORIG
import sqlglot
from sqlglot import exp

_C = {}


def feats(sql):
    if sql in _C: return _C[sql]
    try: t = sqlglot.parse_one(sql or '', read='sqlite')
    except Exception: t = None
    if t is None: _C[sql] = None; return None
    s = t if isinstance(t, exp.Select) else t.find(exp.Select)
    if s is None: _C[sql] = None; return None
    aggs = [e for e in s.expressions if e.find(exp.AggFunc)]
    grp = bool(s.args.get('group'))
    if aggs and grp: form = 'per_group'
    elif aggs and len(aggs) == len(s.expressions):
        form = 'count' if len(aggs) == 1 and aggs[0].find(exp.Count) else 'value'
    else: form = 'list'
    lim = s.args.get('limit')
    try: lv = int(lim.expression.sql()) if lim is not None and lim.expression is not None else None
    except Exception: lv = -1
    limit = 'none' if lv is None else ('1' if lv == 1 else 'k')
    order = 'none'
    if s.args.get('order'):
        order = 'desc' if any(o.args.get('desc') for o in s.args['order'].expressions) else 'asc'
    star = any(isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star)) for e in s.expressions)
    v = dict(form=form, limit=limit, order=order, proj='star' if star else 'cols',
             stat='yes' if aggs else 'no', count='yes' if aggs and all(e.find(exp.Count) for e in aggs) else 'no',
             per_group='yes' if (aggs and grp) else 'no')
    _C[sql] = v
    return v


def load(split):
    o = ORIG[split]
    if split == 'train':
        F.VARIANTS = {'O·e170槽': ('e170_shapefirst_vhfollow', 'e057首轮池', None)}
        keys, OK, SIG, FORM = F.load_train()
        _, META, SQL, _ = A.load('train')
        S = {}
        for l in open('src/runs/e170_shapefirst_vhfollow/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); S[(str(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
    else:
        F.VARIANTS = {'O·e170槽': ('x', 'e057首轮池', 'e170d_shapefirst_vhfollow')}
        keys, OK, SIG, FORM, _ = F.load_dev()
        _, META, SQL, _ = A.load('dev')
        CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
        t_of = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
        S = {k: CH['e170d_shapefirst_vhfollow']['sql'].get(str(t_of[k]), '') or '' for k in keys}
    pool = ['O·e170槽' if n == 'e057首轮池' else n for n in A.NM]
    SQ = {(n, k): (S[k] if n == 'O·e170槽' else SQL[(n, k)]) for n in pool for k in keys}
    return keys, OK, SIG, FORM, META, SQ, pool


def main():
    FEATS = ['form', 'limit', 'order', 'proj']
    for split in ('train', 'dev'):
        keys, OK, SIG, FORM, META, SQ, pool = load(split)
        def groups(k):
            g = defaultdict(list)
            for n in pool:
                if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
            return g
        rep = lambda g, s, k: max(g[s], key=lambda n: (FORM[(n, k)], -pool.index(n)))
        base = {}
        diffc = Counter(); nwr = 0
        for k in keys:
            g = groups(k)
            if not g: base[k] = OK[(pool[0], k)]; continue
            w = max(g, key=lambda s: (len(g[s]), -min(pool.index(n) for n in g[s])))
            base[k] = OK[(rep(g, w, k), k)]
            right = [s for s in g if OK[(rep(g, s, k), k)]]
            if not base[k] and right:
                nwr += 1
                fw, fr = feats(SQ[(rep(g, w, k), k)]), feats(SQ[(rep(g, right[0], k), k)])
                if fw and fr:
                    for f in FEATS: diffc[f] += fw[f] != fr[f]
                    diffc['任一'] += any(fw[f] != fr[f] for f in FEATS)
        print(f'\n## {split}:简化数票 {100*np.mean(list(base.values())):.2f};数票错且池有正解 {nwr} 轮,正解簇与胜出簇在下列特征上不同:'
              + ' / '.join(f'{f} {diffc[f]}' for f in FEATS + ['任一']))
        gfe = Counter()
        for k in keys:
            gf = feats(META[k]['gold'])
            if gf: gfe[gf['form']] += 1
        print('   gold 答案形式分布:' + ' / '.join(f'{a} {b}' for a, b in gfe.most_common()))
        for subset in (['form'], ['limit'], ['order'], ['proj'], ['form', 'limit'], ['form', 'limit', 'order'], FEATS):
            for gmax in (1, 2, 8):
                w = l = fire = 0
                for k in keys:
                    g = groups(k)
                    if len(g) < 2: continue
                    order_ = sorted(g, key=lambda s: (-len(g[s]), min(pool.index(n) for n in g[s])))
                    win = order_[0]
                    gf = feats(META[k]['gold'])
                    if gf is None: continue
                    fw = feats(SQ[(rep(g, win, k), k)])
                    if fw is None or all(fw[f] == gf[f] for f in subset): continue
                    alts = [s for s in order_[1:] if len(g[win]) - len(g[s]) <= gmax and feats(SQ[(rep(g, s, k), k)])
                            and all(feats(SQ[(rep(g, s, k), k)])[f] == gf[f] for f in subset)]
                    if not alts: continue
                    fire += 1; new = OK[(rep(g, alts[0], k), k)]
                    w += new and not base[k]; l += base[k] and not new
                print(f'   上界·特征 {"+".join(subset):<24} 票差≤{gmax}:开火 {fire:>3} 改对 {w:>3} / 改错 {l:>3}  净 {w-l:+d}({100*(w-l)/len(keys):+.2f}pp)')


if __name__ == '__main__':
    main()
