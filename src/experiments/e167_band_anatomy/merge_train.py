#!/usr/bin/env python3
"""e167-C:槽内"只差投影才采用形状版"合并(预注册:宿主 = train 上投影单改精度 ≥65% 且 ≥20 次的 e057 / e055 / e005)。
train 镜像:对比 基准 / 整条替换 / 投影合并,报整体 QM、赢/输、可翻盘带净、IM。"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e147_train_mirror', 'src/experiments/e163_first_error',
                'src/experiments/e167_band_anatomy', 'src/experiments/e164_flip_band']
import anatomy as A
from transform_probe import canon, run
from repair_mirror import rep
from band import diff
from flip_band import vote

HOSTS = {'e057首轮池': 'e160_shape', 'e055首轮池': 'e160_shape_e055fp', 'e005': 'e160_shape_e005'}


def im(keys, ok):
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    return 100 * sum(all(ok[k] for k in ks) for ks in D.values()) / len(D)


def main():
    keys, META, SQL, _ = A.load('train')
    S = {(n, k): SQL[(n, k)] for n in A.NM for k in keys}
    for host, rn in HOSTS.items():
        d = {}
        for l in open(f'src/runs/{rn}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
        with ProcessPoolExecutor(max_workers=16) as ex:
            res = dict(ex.map(rep, [(k, (d[k]['pred_sql'] or '').strip(), META[k]['db']) for k in keys], chunksize=32))
        for k in keys:
            S[(host + '·全换', k)] = res[k]
            h, v = SQL[(host, k)], res[k]
            S[(host + '·投影合并', k)] = v if diff(h, v) == {'投影'} else h
    names = sorted({a[0] for a in S})
    jobs = sorted({(S[a], META[a[1]]['db']) for a in S} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    CAN = {a: canon(r) for a, r in RAW.items()}
    def ok(s, k):
        g = (META[k]['gold'], META[k]['db']); c = CAN.get((s, META[k]['db']))
        if c is None or c != CAN[g]: return False
        return canon(RAW[(s, META[k]['db'])], True) == canon(RAW[g], True) if 'order by' in META[k]['gold'].lower() else True
    OK = {(n, k): ok(S[(n, k)], k) for n in names for k in keys}
    SIG = {(n, k): CAN.get((S[(n, k)], META[k]['db'])) for n in names for k in keys}
    FORM = {(n, k): float(A.E.SIGN @ A.E.form(S[(n, k)])) for n in names for k in keys}
    B = set()
    for k in keys:
        c = Counter(SIG[(n, k)] for n in A.NM if SIG[(n, k)] is not None).most_common(2)
        if len(c) >= 2 and c[0][1] - c[1][1] <= 1: B.add(k)
    base = {k: vote(A.NM, k, OK, SIG, FORM) for k in keys}
    print(f'train 镜像 基准 QM {100*np.mean(list(base.values())):.2f} / IM {im(keys, base):.2f};可翻盘带 {len(B)} 轮')
    for h in HOSTS:
        for m in ('·全换', '·投影合并'):
            print(f'  单链 {h+m:<16} {100*np.mean([OK[(h+m, k)] for k in keys]):.2f}(宿主 {100*np.mean([OK[(h, k)] for k in keys]):.2f})')
    def show(tag, pool):
        nv = {k: vote(pool, k, OK, SIG, FORM) for k in keys}
        w = sum(nv[k] and not base[k] for k in keys); l = sum(base[k] and not nv[k] for k in keys)
        wi = sum(nv[k] and not base[k] for k in B); li = sum(base[k] and not nv[k] for k in B)
        print(f'  {tag:<36} QM {100*np.mean(list(nv.values())):.2f}({w}/{l})  带内 {wi}/{li}  IM {im(keys, nv):.2f}')
    for m in ('·全换', '·投影合并'):
        print(f'\n## 方式 {m}')
        for h in HOSTS: show(f'只换 {h}', [h + m if n == h else n for n in A.NM])
        show('e057 + e005', [h + m if n == h and h in ('e057首轮池', 'e005') else n for n in A.NM for h in [n]])
        show('三槽 e057 + e055 + e005', [n + m if n in HOSTS else n for n in A.NM])


if __name__ == '__main__':
    main()
