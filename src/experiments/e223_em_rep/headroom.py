#!/usr/bin/env python3
"""e223 零 GPU:胜出簇内选代表对 EM 的头寸(train 镜像集,T1 池,简化数票)。
胜出簇 = 执行签名最多票(平票取槽位靠前);现选代表 = 写法先验 FORM 最高。EM = 官方 evaluator exact match。
报:现代表 EM 率、簇内 oracle EM 率、"代表 EM 错但簇内有 EM 对"的轮数,并按首轮 / 追问拆。"""
import json, os, sys
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e202_post_checks', 'src/experiments/e149_oracle_anatomy']
import j5 as J
import anatomy as A
from eval.evaluation import Evaluator

EV = Evaluator()


def em(sql, gold, db):
    try: return bool(EV.eval_exact_match(A.parsed(sql, db), A.parsed(gold, db)))
    except Exception: return False


def main():
    d = J.build('train'); P = d['P']; out = defaultdict(int)
    rows = []
    for k in d['keys']:
        db = d['META'][k]['db']; gold = d['META'][k]['gold']
        g = defaultdict(list)
        for s, n in enumerate(P):
            if d['SIG'][(n, k)] is not None: g[d['SIG'][(n, k)]].append((s, n))
        if not g: continue
        w = max(g, key=lambda x: (len(g[x]), -min(s for s, _ in g[x])))
        mem = g[w]; rep = max(mem, key=lambda x: (d['FORM'][(x[1], k)], -x[0]))
        ems = {n: em(d['SQ'][(n, k)], gold, db) for _, n in mem}
        t = 'first' if k[1] == 0 else 'follow'
        out[t + '_n'] += 1; out[t + '_rep'] += ems[rep[1]]; out[t + '_or'] += any(ems.values())
        rows.append(dict(key=list(k), mem=[n for _, n in mem], rep=rep[1], ems=ems, ts=bool(d['lab'](rep[1], k))))
    for t in ('first', 'follow'):
        n = out[t + '_n']
        print(f'{t}: {n} 轮;现代表 EM {100*out[t+"_rep"]/n:.2f}%;簇内 oracle EM {100*out[t+"_or"]/n:.2f}%;头寸 {out[t+"_or"]-out[t+"_rep"]} 轮')
    json.dump(rows, open('src/experiments/e223_em_rep/rows_train.json', 'w'))


if __name__ == '__main__':
    main()
