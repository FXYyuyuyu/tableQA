#!/usr/bin/env python3
"""e197 与投票直接相关的候选链设计指标(用户要求):对 train 运行库中任一链 X,替换 e170 池中 e005 或 e007(保持 8 条)后:
  争议轮(替换后 ≥2 组)上 X 加入正确组 / 加入错误组的次数与比值;
  翻对 = 基准数票错 → 替换后对(X 使正确组成为多数);翻错 = 基准对 → 替换后错;按库 5 折各折净值与最小折;
  单链(官方口径)、与被替换链的相同率、与池多数派同错率;QM / IM 变化。
标签 = e193 官方口径(删 DISTINCT)。用法:python vote_metrics.py [链,...](缺省 = 运行库全部)"""
import json, os, random, sys
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate']
from upper import load
from transform_probe import run, canon
import anatomy as A

LIB = ['e147_allin', 'e147_e057fp', 'e160_both', 'e160_shape', 'e160_shape_compedit', 'e160_shape_e005', 'e160_shape_e007', 'e160_shape_e055fp',
       'e160_vh', 'e161_split', 'e167_shape_chainrw', 'e167_shape_edit', 'e167_shape_plan2', 'e171_carry', 'e172_poolshape', 'e175_opsfirst',
       'e176_opfirst', 'e176_opfirst_a1', 'e176_opfirst_a2', 'e176_opfirst_a3', 'e177_opfirst_a4', 'e178_opfirst_a5', 'e178_opfirst_a5i',
       'e179_opfirst_a6', 'e179_opfirst_a6b', 'e179_opfirst_a7']


def main():
    lib = sys.argv[1].split(',') if len(sys.argv) > 1 else LIB
    extra = [r for r in lib if r.startswith('e19')]
    keys, OK, SIG, FORM, META, SQ, pool = load('train')
    ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json'))
    miss = [r for r in lib if f'{r}|{keys[0][0]}|{keys[0][1]}' not in ND]
    if miss:
        import labels as LB
        ND.update(LB.build('train', miss)); json.dump(ND, open('src/experiments/e193_baserate/nd_labels_train.json', 'w'))
    lab = lambda n, k: ND[f'{n}|{k[0]}|{k[1]}']
    for r in lib:
        for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); k = (str(t['dialog_id']), int(t['turn_id']))
            if k in META: SQ[(r, k)] = (t['pred_sql'] or '').strip()
    jobs = sorted({(SQ[(r, k)], META[k]['db']) for r in lib for k in keys})
    with ProcessPoolExecutor(max_workers=24) as ex: CAN = {a: (canon(x) if x is not None else None) for a, x in ex.map(run, jobs, chunksize=64)}
    for r in lib:
        for k in keys:
            SIG[(r, k)] = CAN.get((SQ[(r, k)], META[k]['db'])); FORM[(r, k)] = float(A.E.SIGN @ A.E.form(SQ[(r, k)]))
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    dbs = sorted({META[k]['db'] for k in keys}); rng = random.Random(0); rng.shuffle(dbs); fold = {db: i % 5 for i, db in enumerate(dbs)}

    def vote(P, k):
        g = defaultdict(list)
        for n in P:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if not g: return lab(P[0], k), g
        b = max(g, key=lambda s: (len(g[s]), -min(P.index(x) for x in g[s])))
        return lab(max(g[b], key=lambda x: (FORM[(x, k)], -P.index(x))), k), g
    for sw in filter(None, os.environ.get('BASE_SWAP', '').split(',')):      # 底座换槽,如 e055首轮池=e179_opfirst_a7(e182 底座)
        a, b = sw.split('='); pool = [b if n == a else n for n in pool]
    base = {k: vote(pool, k)[0] for k in keys}
    q0 = 100 * np.mean(list(base.values())); i0 = 100 * np.mean([all(base[k] for k in ks) for ks in D.values()])
    print(f'e170 池(官方口径)QM {q0:.2f} / IM {i0:.2f};单链 ' + ' '.join(f'{n[:6]} {100*np.mean([lab(n, k) for k in keys]):.1f}' for n in pool))
    print(f'{"链":<20}{"换":<5}{"单链":>6}{"相同率":>7}{"入对组":>7}{"入错组":>7}{"比":>6}{"翻对":>5}{"翻错":>5}{"精度":>6}{"各折净":>18}{"QM":>8}{"IM":>8}')
    rows = []
    for X in lib + [n for n in ('e005', 'e007') if False]:
        for old in ('e005', 'e007'):
            P = [X if n == old else n for n in pool]
            jr = jw = 0; fr = fw = 0; fn = [0] * 5; nv = {}
            for k in keys:
                ok, g = vote(P, k); nv[k] = ok
                if len(g) >= 2 and SIG[(X, k)] is not None:
                    jr += lab(X, k); jw += not lab(X, k)
                if ok != base[k]:
                    fr += ok; fw += not ok; fn[fold[META[k]['db']]] += 1 if ok else -1
            same = 100 * np.mean([SIG[(X, k)] is not None and SIG[(X, k)] == SIG[(old, k)] for k in keys])
            q = 100 * np.mean(list(nv.values())); im = 100 * np.mean([all(nv[k] for k in ks) for ks in D.values()])
            rows.append((X, old, fr - fw))
            print(f'{X:<20}{old:<5}{100*np.mean([lab(X, k) for k in keys]):>6.1f}{same:>7.1f}{jr:>7}{jw:>7}{jr/max(jw,1):>6.2f}{fr:>5}{fw:>5}'
                  f'{100*fr/max(fr+fw,1):>5.0f}%{str(fn):>18}{q-q0:>+8.2f}{im-i0:>+8.2f}')


if __name__ == '__main__':
    main()
