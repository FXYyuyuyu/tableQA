#!/usr/bin/env python3
"""e289 按测试库口径的留一:train(自造测试库标签)/ dev(官方)两划分,现役池 8 槽逐一置空(投票层近似:历史不变),复刻部署栈 QM / 整段 与赢输;再试去两条。"""
import itertools, json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e278_train_testsuite')]
import sel as S
NM = ['e055fp', 'plan2', 'edit', 'e170', 'e005', 'A7', 'chainrw', 'compedit']


def run(T, drop):
    T2 = json.loads(json.dumps(T))
    for t in T2:
        t['cands'] = [c for c in t['cands'] if c['slot'] not in drop]
        if t.get('route') and 0 in drop: t['route'] = None
    ch = [S.select(t) for t in T2]; q = [c['ok'] for c in ch]
    D = defaultdict(list)
    for t, o in zip(T2, q): D[t['did']].append(o)
    return q, 100 * np.mean(q), 100 * sum(all(v) for v in D.values()) / len(D)


def main():
    TS = json.load(open(os.path.join(REPO, 'src/experiments/e278_train_testsuite/ts_labels_train.json')))
    TR = S.prepare('train')
    for t in TR:
        for c in t['cands']: c['ok'] = bool(c['sql']) and bool(TS.get('\x1f'.join((c['sql'], t['gold'], t['db'])), 0))
    DV = S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')
    for nm, T in (('train(测试库口径)', TR), ('dev(官方)', DV)):
        qb, a, b = run(T, set()); print(f'== {nm}:8 链 QM {a:.2f} 整段 {b:.2f}')
        for drops in [(i,) for i in range(8)] + [(7, i) for i in range(7)]:
            q, x, y = run(T, set(drops))
            print(f'   去 {"+".join(NM[d] for d in drops):<18} QM {x:.2f}({x-a:+.2f}) 整段 {y:.2f}({y-b:+.2f}) 赢/输 {sum(v and not u for u, v in zip(qb, q))}/{sum(u and not v for u, v in zip(qb, q))}', flush=True)


if __name__ == '__main__':
    main()
