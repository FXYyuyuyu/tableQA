#!/usr/bin/env python3
"""e168-G:其他门控候选的 J5(零 GPU)。在"有分歧"轮上,按候选门控信号分层看数票准确率与可赚量:
  G_ind  胜出簇阵营数(已测,对照)
  G_div  胜出簇内部写法多样性:成员 SQL 规范化后不同写法数(同一写法的多票 = 复制式一致)
  G_emp  胜出簇执行结果为空 / 单个 NULL
  G_prev 上一轮也在门控内(级联不确定)
  G_ncl  簇数 ≥3(分歧分散)
报"当前被信任区"(票差≥2 且阵营≥3)内能否再挑出数票不可靠的子段。"""
import os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e168_pandas_ref']
import anatomy as A
from blocs import load
from transform_probe import run
import ref as RF
import sqlglot


def skel(s):
    try: return sqlglot.parse_one(s, read='sqlite').sql(dialect='sqlite', normalize=True, pretty=False).lower()
    except Exception: return re.sub(r'\s+', ' ', (s or '').lower()).strip()


def main():
    bm = RF.bloc_map()
    for split in ('train', 'dev'):
        keys, OK, SIG, FORM = load(split)
        _, META, SQL, _ = A.load(split)
        info = {}
        for k in keys:
            g = defaultdict(list)
            for n in A.NM:
                if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
            if len(g) < 2: continue
            best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
            cnt = sorted((len(v) for v in g.values()), reverse=True)
            rep = max(g[best], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
            info[k] = dict(gap=cnt[0] - cnt[1], ind=len({bm[n] for n in g[best]}), ncl=len(g), win=cnt[0],
                           div=len({skel(SQL[(n, k)]) for n in g[best]}), sig=best, vok=OK[(rep, k)],
                           has=any(OK[(n, k)] for n in A.NM))
        for k, x in info.items():
            x['emp'] = x['sig'] in ((), ("(None,)",))
            p = (k[0], k[1] - 1)
            x['prev'] = p in info and (info[p]['gap'] <= 1 or info[p]['ind'] <= 2)
        N = len(keys)
        def row(name, S):
            if not S: print(f'    {name:<40} 0'); return
            v = sum(x['vok'] for x in S); gain = sum(not x['vok'] and x['has'] for x in S)
            print(f'    {name:<40}{len(S):>5} 轮 数票对 {100*v/len(S):5.1f}%  可赚 {gain:>3}({100*gain/N:.2f}pp)')
        X = list(info.values())
        trusted = [x for x in X if x['gap'] >= 2 and x['ind'] >= 3]
        band = [x for x in X if x['gap'] <= 1]
        low = [x for x in X if x['gap'] >= 2 and x['ind'] <= 2]
        print(f'\n######## {split}:有分歧 {len(X)} 轮')
        for tag, P in (('被信任区(票差≥2·阵营≥3)', trusted), ('可翻盘带', band), ('票差大·低独立', low)):
            print(f'  [{tag}] {len(P)} 轮')
            row('全部', P)
            row('胜出簇写法数=1(复制式一致)', [x for x in P if x['div'] == 1])
            row('胜出簇写法数≥2', [x for x in P if x['div'] >= 2])
            row('胜出簇写法数/票数 ≤0.5', [x for x in P if x['div'] / x['win'] <= 0.5])
            row('胜出结果为空或单 NULL', [x for x in P if x['emp']])
            row('上一轮也在门控内', [x for x in P if x['prev']])
            row('簇数≥3', [x for x in P if x['ncl'] >= 3])



if __name__ == '__main__':
    main()
