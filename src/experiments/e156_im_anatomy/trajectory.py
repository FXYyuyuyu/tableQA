#!/usr/bin/env python3
"""e156-D:错误集中度与"按对话整段选链"(dev,零 GPU;TS = chan_eval 官方标签)。
  - 部署与各单链:QM、IM、每段失败对话平均错几轮(集中度);
  - 整段选链:每段对话选一条链整段提交,链分 = 该链各轮答案落在当轮最大执行簇里的轮数(与共识一致度,gold-free),平分取单链最强者;
  - 混合:逐轮数票,但只在"当轮最大簇与次大簇票数相差 ≤1"时改用整段选链的那条链的答案。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
import anatomy as A
from transform_probe import canon, run

keys, META, SQL, TSL = A.load('dev')
DEP = {(k.split('|')[0], int(k.split('|')[1])): v for k, v in json.load(open('src/experiments/e156_im_anatomy/deploy_ts.json')).items()}
jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys})
with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
CAN = {a: canon(r) for a, r in RAW.items()}
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
def summ(name, ok):
    nd = len(D); full = sum(all(ok[k] for k in ks) for ks in D.values())
    fail = [ks for ks in D.values() if not all(ok[k] for k in ks)]
    conc = sum(sum(not ok[k] for k in ks) for ks in fail) / max(len(fail), 1)
    print(f'  {name:<26} QM {100*sum(ok.values())/len(keys):6.2f}  IM {100*full/nd:6.2f}  失败对话平均错 {conc:.2f} 轮')
print('单链与部署:')
summ('部署 72.40', DEP)
for n in A.NM: summ(n, {k: TSL[(n, k)] for k in keys})
single = {n: sum(TSL[(n, k)] for k in keys) for n in A.NM}; order = sorted(A.NM, key=lambda n: -single[n])
top = {}; margin = {}
for k in keys:
    g = Counter(CAN.get((SQL[(n, k)], META[k]['db'])) for n in A.NM if CAN.get((SQL[(n, k)], META[k]['db'])) is not None)
    mc = g.most_common(2); top[k] = mc[0][0] if mc else None
    margin[k] = (mc[0][1] - (mc[1][1] if len(mc) > 1 else 0)) if mc else 0
traj = {}
for d, ks in D.items():
    sc = {n: sum(CAN.get((SQL[(n, k)], META[k]['db'])) == top[k] for k in ks) for n in A.NM}
    best = max(A.NM, key=lambda n: (sc[n], -order.index(n)))
    for k in ks: traj[k] = TSL[(best, k)]
print('整段选链:'); summ('按共识一致度整段选链', traj)
for th in (0, 1, 2):
    mix = {}
    for d, ks in D.items():
        sc = {n: sum(CAN.get((SQL[(n, k)], META[k]['db'])) == top[k] for k in ks) for n in A.NM}
        best = max(A.NM, key=lambda n: (sc[n], -order.index(n)))
        for k in ks: mix[k] = TSL[(best, k)] if margin[k] <= th else DEP[k]
    summ(f'混合(票差 ≤{th} 时用整段链)', mix)
