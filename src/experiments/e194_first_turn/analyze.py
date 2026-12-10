#!/usr/bin/env python3
"""e194 首轮专项:首轮争议轮上用反向似然(e189 V0 = s0 / V2 = s2)辅助选择。标签 = e193 官方口径(删 DISTINCT)。
规则族:R1 票差 ≤G 且反向分领先 >δ 改选;R2 组分 = 票数 + λ×轮内标准化反向分。
按库 5 折交叉验证:在 4 折上选参数(净改对最多,平手取更保守),在留出折评估;报 CV 合计改对 / 改错 / 精度,以及首轮 QM 与 IM(其余轮用基准数票)。
门(e193 校正):CV 净 ≥ +3、赢 > 输、改选精度 ≥ 71%。用法:python analyze.py train  |  python analyze.py dev <V> <rule> <param...>"""
import json, os, random, sys
import numpy as np
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate']


def load_turns(split, lab):
    T = defaultdict(list)
    for l in open(f'src/experiments/e189_noisy_channel/scores_{split}_v2.jsonl', encoding='utf-8'):
        r = json.loads(l)
        if int(r['key'][1]) != 0 or r['s0'] is None or r.get('s2') is None: continue
        r['ok'] = lab(r['rep'], (r['key'][0], 0)); T[r['key'][0]].append(r)
    return T


def decide(gs, V, rule, p):
    o = sorted(gs, key=lambda x: -x['votes']); win = o[0]          # 文件顺序 = 池顺序,平票取先出现者(同数票)
    if rule == 'R1':
        G, d = p
        alts = [x for x in o[1:] if win['votes'] - x['votes'] <= G and x[V] - win[V] > d]
        return max(alts, key=lambda x: x[V]) if alts else win
    lam, = p
    s = np.array([x[V] for x in gs]); z = (s - s.mean()) / max(s.std(), 1.0)
    sc = [x['votes'] + lam * zi for x, zi in zip(gs, z)]
    best = max(range(len(gs)), key=lambda i: (sc[i], gs[i]['votes'], -i))
    return gs[best]


GRID = [('R1', (G, d)) for G in (1, 2) for d in (0, 1, 2, 4, 8)] + [('R2', (lam,)) for lam in (0.25, 0.5, 1.0, 2.0)]


def evalp(T, ds, V, rule, p):
    w = l = 0
    for d in ds:
        gs = T[d]; o = sorted(gs, key=lambda x: -x['votes']); new = decide(gs, V, rule, p)
        if new is not o[0]: w += new['ok'] and not o[0]['ok']; l += o[0]['ok'] and not new['ok']
    return w, l


def main():
    split = sys.argv[1]
    from upper import load
    keys, OK, SIG, FORM, META, SQ, pool = load(split)
    if split == 'train':
        ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
        lab = lambda n, k: ND[f'{n}|{k[0]}|{k[1]}']
    else:
        lab = lambda n, k: OK[(n, k)]
    T = load_turns(split, lab)
    dbs = {d: META[(d, 0)]['db'] for d in T}
    print(f'## {split}:首轮争议轮 {len(T)}')
    if split == 'train':
        for V in ('s0', 's2'):
            print(f'  {V} 全 train(参考,非 CV):' + ';'.join(f'{r}{p} {"/".join(map(str, evalp(T, T, V, r, p)))}' for r, p in GRID))
        udb = sorted(set(dbs.values())); rng = random.Random(0); rng.shuffle(udb)
        fold = {db: i % 5 for i, db in enumerate(udb)}
        for V in ('s0', 's2'):
            W = L = 0; picks = []
            for f in range(5):
                tr = [d for d in T if fold[dbs[d]] != f]; te = [d for d in T if fold[dbs[d]] == f]
                best = max(GRID, key=lambda rp: (lambda w, l: (w - l, -(w + l)))(*evalp(T, tr, V, *rp)))
                w, l = evalp(T, te, V, *best); W += w; L += l; picks.append(best)
            print(f'  {V} 库 5 折 CV:改对 {W} / 改错 {L},净 {W-L:+d},精度 {100*W/max(W+L,1):.0f}%;各折所选 {picks}')
    else:
        V, rule = sys.argv[2], sys.argv[3]; p = tuple(float(x) if '.' in x else int(x) for x in sys.argv[4:])
        w, l = evalp(T, T, V, rule, p)
        print(f'  dev {V} {rule}{p}:改对 {w} / 改错 {l},净 {w-l:+d}({100*(w-l)/len(keys):+.2f}pp)')


if __name__ == '__main__':
    main()
