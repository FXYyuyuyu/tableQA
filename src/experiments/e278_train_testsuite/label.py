#!/usr/bin/env python3
"""e278:用自造测试库给 train 候选打测试库口径标签(原库 + 副本全一致)。输出 ts_labels_train.json({sql\x1fgold\x1fdb: 0/1})。
并报:候选与复刻部署栈提交在原库口径(官方语义)/ 测试库口径下的准确率、E 类比例(原库对、测试库错),与 dev 官方口径对照。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e278_train_testsuite'), os.path.join(REPO, 'src/experiments/e273_select_train')]
import tsjudge as TJ
import sel as S
TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')


def main():
    T = S.prepare('train')
    jobs = sorted({(c['sql'], t['gold'], t['db']) for t in T for c in t['cands'] if c['sql']})
    out = os.path.join(REPO, 'src/experiments/e278_train_testsuite/ts_labels_train.json')
    with ProcessPoolExecutor(20) as ex: RES = dict(ex.map(TJ.judge, jobs, chunksize=8))
    json.dump({'\x1f'.join(a): int(v[1]) for a, v in RES.items()}, open(out, 'w'))
    ex_ok = lambda c, t: c['ok']
    ts_ok = lambda c, t: bool(c['sql']) and RES[(c['sql'], t['gold'], t['db'])][1]
    nc = sum(1 for t in T for c in t['cands'])
    e = sum(1 for t in T for c in t['cands'] if c['ok'] and not ts_ok(c, t))
    print(f'train 候选 {nc}:原库口径对 {100*sum(c["ok"] for t in T for c in t["cands"])/nc:.2f}% / 测试库口径对 {100*sum(ts_ok(c, t) for t in T for c in t["cands"])/nc:.2f}%;E 类(原库对、测试库错){e}({100*e/nc:.2f}%)')
    sub = [S.select(t) for t in T]
    D = defaultdict(list)
    for t, c in zip(T, sub): D[t['did']].append((c['ok'], ts_ok(c, t)))
    print(f'train 复刻部署栈提交:原库口径 QM {100*sum(c["ok"] for c in sub)/len(T):.2f} 整段 {100*sum(all(a for a, b in v) for v in D.values())/len(D):.2f} | '
          f'测试库口径 QM {100*sum(ts_ok(c, t) for t, c in zip(T, sub))/len(T):.2f} 整段 {100*sum(all(b for a, b in v) for v in D.values())/len(D):.2f};'
          f'提交中 E 类 {sum(c["ok"] and not ts_ok(c, t) for t, c in zip(T, sub))} 轮')


if __name__ == '__main__':
    main()
