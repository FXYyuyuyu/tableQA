#!/usr/bin/env python3
"""e171-J5b:对话级继承一致性。
(1) train 全量 gold:追问轮各维度"保留"决定的自相关——P(本轮决定 = 本段上一次追问的决定) vs 独立假设 p²+(1-p)²。
(2) train 镜像部署式答案:模型决定准确率 vs "复制本段上一次(模型自己的)决定"的准确率;
    冲突改用规则(模型决定 ≠ 自己上一次决定时改成上一次决定)的修对 / 改坏。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e158_calibration_hints', 'src/experiments/e171_shape_carry']
import anatomy as A
from blocs import load
from h1_rule import rewrite as h1b
from j5 import shape
from mtsql.data.loader import load_dialogues
DIMS = ('列', '分组', '排序条数', '形式')


def decisions(sqls):
    """sqls:一段对话的逐轮 SQL;返回 {t: {dim: keep?}},t ≥ 1。"""
    sh = [shape(s) for s in sqls]; out = {}
    for t in range(1, len(sqls)):
        if sh[t] is None or sh[t - 1] is None: continue
        out[t] = {d: sh[t][d] == sh[t - 1][d] for d in DIMS}
    return out


def main():
    D = load_dialogues('sparc', 'train')
    print('## (1) train 全量 gold 的继承决定自相关')
    for d in DIMS:
        same = tot = keep = n = 0
        for dl in D:
            dec = decisions([t['query'] for t in dl['interaction']])
            ts = sorted(dec)
            for t in ts:
                keep += dec[t][d]; n += 1
            for a, b in zip(ts, ts[1:]):
                same += dec[a][d] == dec[b][d]; tot += 1
        p = keep / n
        print(f'  {d:<8} 保留率 {100*p:.0f}%;相邻追问决定相同 {100*same/tot:.1f}%  vs 独立假设 {100*(p*p+(1-p)*(1-p)):.1f}%(n={tot})')
    # (2) train 镜像部署式答案
    keys, META, SQL, _ = A.load('train'); _, OK, SIG, FORM = load('train')
    mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))
    FIN = {}
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if not g: FIN[k] = SQL[(A.NM[0], k)]; continue
        best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
        r = max(g[best], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
        q = D[mids[int(k[0])]]['interaction'][k[1]]['utterance']
        FIN[k] = h1b(SQL[(r, k)], q, True) or SQL[(r, k)]
    by = defaultdict(dict)
    for k in keys: by[k[0]][k[1]] = k
    print('\n## (2) train 镜像部署式答案')
    for d in DIMS:
        c = Counter()
        for did, tk in by.items():
            T = sorted(tk)
            pd = decisions([FIN[tk[t]] for t in T]); gd = decisions([META[tk[t]]['gold'] for t in T])
            ts = [t for t in sorted(pd) if t in gd]
            for a, b in zip(ts, ts[1:]):
                c['n'] += 1
                c['模型对'] += pd[b][d] == gd[b][d]
                c['复制对'] += pd[a][d] == gd[b][d]
                if pd[b][d] != pd[a][d]:
                    c['冲突'] += 1
                    c['改用后修对'] += pd[a][d] == gd[b][d]
                    c['改用后改坏'] += pd[b][d] == gd[b][d]
        print(f'  {d:<8} n={c["n"]}:模型决定准确 {100*c["模型对"]/c["n"]:.1f}% / 复制上一次 {100*c["复制对"]/c["n"]:.1f}%;'
              f'冲突 {c["冲突"]} 轮,改用惯性 修对 {c["改用后修对"]} / 改坏 {c["改用后改坏"]}')


if __name__ == '__main__':
    main()
