#!/usr/bin/env python3
"""e236 评估:单链(对首轮相同的基准)追问 / 单链 IM;开火轮按"上一轮 本链对错 × 池对错"分组的改对 / 改错。"""
import json, os, sys
from collections import defaultdict, Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.pipeline.runner import _pool_hint
import nodistinct as N
from transform_probe import canon
import importlib.util as _iu
_sp = _iu.spec_from_file_location('d221', 'src/experiments/e221_follow_lesson/diag.py'); _d = _iu.module_from_spec(_sp); _sp.loader.exec_module(_d); labels = _d.labels
split, base, run, cfgp, poolf = sys.argv[1:6]
cfg = RunConfig.from_yaml(cfgp)
la, _ = labels(split)
if split == 'train':
    ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json')); lb = lambda k: ND.get(f'{run}|{k[0]}|{k[1]}', False); la0 = lambda k: ND.get(f'{base}|{k[0]}|{k[1]}', False)
else:
    CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
    RI = {(str(r['dialog_id']), r['turn_id']): str(i) for i, r in enumerate(json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl'))}
    lb = lambda k: bool(CH[run]['ts'].get(RI[k], False)); la0 = lambda k: bool(CH[base]['ts'].get(RI[k], False))
PL = {(str(x['dialog_id']), int(x['turn_id'])): x['sql'] for x in map(json.loads, open(poolf))}
T = {(str(t['dialog_id']), int(t['turn_id'])): t for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
# 池对上一轮是否正确:用同口径判对(dev 用 TS,train 用官方口径标签不可得 → 以池答案执行与 gold 比较)
def pool_ok(k):
    t = T[k]; p, g = N.job((PL[k], t['db_id']))[1], N.job((t['gold'], t['db_id']))[1]
    return p is not None and g is not None and canon(p) == canon(g)
C = defaultdict(lambda: [0, 0, 0]); keys = sorted(T)
for k in keys:
    if k[1] == 0: continue
    fired = bool(_pool_hint(cfg, k[0], k[1], T[(k[0], k[1] - 1)]['pred_sql'], T[k]['db_id']))
    a, b = la0(k), lb(k)
    grp = '未开火' if not fired else ('开火·' + ('本链上轮对' if lb((k[0], k[1] - 1)) else '本链上轮错') + '·' + ('池上轮对' if pool_ok((k[0], k[1] - 1)) else '池上轮错'))
    for g in (grp, '全部追问'):
        s = C[g]; s[0] += 1; s[1] += (b and not a); s[2] += (a and not b)
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
im = lambda f: 100 * sum(all(f(k) for k in ks) for ks in D.values()) / len(D)
fo = [k for k in keys if k[1] > 0]
print(f'## {split} {run}:追问 {100*sum(la0(k) for k in fo)/len(fo):.2f}→{100*sum(lb(k) for k in fo)/len(fo):.2f};单链 IM {im(la0):.2f}→{im(lb):.2f}')
for g in sorted(C): print(f'   {g:<26} 轮 {C[g][0]:>4}  改对 {C[g][1]:>3} / 改错 {C[g][2]:>3}')
