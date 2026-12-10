#!/usr/bin/env python3
"""e203 加权多数投票(用户第 1 点):把"槽位数量"与"票权"分开。不拟合:权重 = 单链 train 准确率的对数几率 log(p/(1−p))
(独立成员下的最优权重,Nitzan & Paroush 1982 / Shapley & Grofman 1984),或弱链 ε(只在平票时起作用)。
基线 = T1(e170 池 + A7 换 e007)均权。额外成员(有 dev 运行的):状态编译 SC、A5、A6b、A5i、e160 形状单链等。
报 train(官方口径)QM / IM、对 T1 赢 / 输、精度、库 5 折净;门 = 精度 ≥71%、净 ≥ +3、无负折。"""
import json, math, os, random, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy']
import j5 as J
from transform_probe import run, canon
import anatomy as A

EXTRA = {'S3': 'e206_stcomp3_fix', 'SC': 'e201_stcomp', 'A5': 'e178_opfirst_a5', 'A6b': 'e179_opfirst_a6b', 'A5i': 'e178_opfirst_a5i', 'A6': 'e179_opfirst_a6'}


def setup():
    d = J.build('train'); keys = d['keys']; META = d['META']
    ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
    miss = [r for r in EXTRA.values() if f'{r}|0|0' not in ND]
    if miss:
        import labels as LB
        ND.update(LB.build('train', miss)); json.dump(ND, open('src/experiments/e193_baserate/nd_labels_train.json', 'w'))
    for nm, r in EXTRA.items():
        for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); k = (str(t['dialog_id']), int(t['turn_id']))
            if k in META: d['SQ'][(nm, k)] = (t['pred_sql'] or '').strip()
    jobs = sorted({(d['SQ'][(nm, k)], META[k]['db']) for nm in EXTRA for k in keys})
    with ProcessPoolExecutor(max_workers=24) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    for nm in EXTRA:
        for k in keys:
            r = RAW[(d['SQ'][(nm, k)], META[k]['db'])]; d['SIG'][(nm, k)] = canon(r) if r is not None else None
            d['FORM'][(nm, k)] = float(A.E.SIGN @ A.E.form(d['SQ'][(nm, k)]))
    lab0 = d['lab']
    d['lab'] = lambda n, k: ND[f'{EXTRA[n]}|{k[0]}|{k[1]}'] if n in EXTRA else lab0(n, k)
    return d


def main():
    d = setup(); keys = d['keys']; T1 = d['P']
    acc = {n: np.mean([d['lab'](n, k) for k in keys]) for n in T1 + list(EXTRA)}
    lo = {n: math.log(p / (1 - p)) for n, p in acc.items()}
    print('单链(官方口径)与对数几率权重:' + ';'.join(f'{n} {100*acc[n]:.1f}/{lo[n]:.2f}' for n in acc))
    json.dump({'acc': acc, 'logodds': lo}, open('src/experiments/e203_weighted_vote/weights_train.json', 'w'), ensure_ascii=False, indent=1)
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    dbs = sorted({d['META'][k]['db'] for k in keys}); rng = random.Random(0); rng.shuffle(dbs); fold = {db: i % 5 for i, db in enumerate(dbs)}

    def vote(P, W, k):
        g = defaultdict(list)
        for n in P:
            if d['SIG'][(n, k)] is not None: g[d['SIG'][(n, k)]].append(n)
        if not g: return d['lab'](P[0], k)
        b = max(g, key=lambda s: (round(sum(W[n] for n in g[s]), 9), len(g[s]), -min(P.index(n) for n in g[s])))
        return d['lab'](max(g[b], key=lambda n: (d['FORM'][(n, k)], -P.index(n))), k)
    U = lambda P: {n: 1.0 for n in P}
    base = {k: vote(T1, U(T1), k) for k in keys}
    q0 = 100 * np.mean(list(base.values())); i0 = 100 * np.mean([all(base[k] for k in ks) for ks in D.values()])
    print(f'T1 均权:QM {q0:.2f} / IM {i0:.2f}')
    eps = 1e-3
    CONF = {
        'W1 T1 对数几率': (T1, {n: lo[n] for n in T1}),
        'W1b T1 对数几率(下限 0.5)': (T1, {n: max(lo[n], 0.5) for n in T1}),
    }
    for extra in ([['S3'], ['SC'], ['S3', 'A5i']] if os.environ.get('ONLY_S3') else (['SC'], ['A5'], ['A6b'], ['SC', 'A5i'], ['SC', 'A6b'], ['SC', 'A5', 'A6b', 'A5i'])):
        P = T1 + extra; tag = '+'.join(extra)
        CONF[f'W2 T1 均权 + {tag} 均权'] = (P, U(P))
        CONF[f'W3 T1 均权 + {tag} 只破平票(ε)'] = (P, dict(U(T1), **{n: eps for n in extra}))
        CONF[f'W4 全对数几率 + {tag}'] = (P, {n: lo[n] for n in P})
        CONF[f'W5 T1 对数几率 + {tag} 只破平票'] = (P, dict({n: lo[n] for n in T1}, **{n: eps for n in extra}))
    print(f'{"配置":<44}{"QM":>8}{"IM":>8}{"赢":>4}{"输":>4}{"精度":>6}{"各折净":>20}')
    for name, (P, W) in CONF.items():
        v = {k: vote(P, W, k) for k in keys}
        q = 100 * np.mean(list(v.values())); im = 100 * np.mean([all(v[k] for k in ks) for ks in D.values()])
        w = sum(v[k] and not base[k] for k in keys); l = sum(base[k] and not v[k] for k in keys)
        fn = [0] * 5
        for k in keys: fn[fold[d['META'][k]['db']]] += (v[k] and not base[k]) - (base[k] and not v[k])
        ok = '过门' if w + l and 100 * w / (w + l) >= 71 and w - l >= 3 and min(fn) >= 0 else ''
        print(f'{name:<44}{q:>8.2f}{im:>8.2f}{w:>4}{l:>4}{100*w/max(w+l,1):>5.0f}%{str(fn):>20} {ok}')


if __name__ == '__main__':
    main()
