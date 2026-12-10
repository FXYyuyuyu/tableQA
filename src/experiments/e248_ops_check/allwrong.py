#!/usr/bin/env python3
"""e248 补充诊断(train):池内 8 链全错的轮,投票答案相对 gold 错在哪些成分(AST 差分 gold→预测),分首轮 / 追问;
追问再看上一轮池答案是否正确(级联 vs 本轮)。复用 check_j5 的判对缓存 ok_train.json。"""
import json, os, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e248_ops_check', 'src/experiments/e184_sync_gate']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR, opdiff as O
POOL = ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit']
T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in POOL]
keys = sorted(T[0], key=lambda k: (int(k[0]), k[1])); n = len(keys)
OK = json.load(open('src/experiments/e248_ops_check/ok_train.json')); ok = {(c, k): OK[c * n + q] for c in range(8) for q, k in enumerate(keys)}
def vote(k):
    grp = {}
    for c in range(8):
        s = SR.sig(T[c][k]['pred_sql'] or '', T[c][k]['db_id'], 'sparc')
        if s is not None: grp.setdefault(s, []).append(c)
    return min(grp[max(grp, key=lambda s: (len(grp[s]), -min(grp[s])))]) if grp else 0
V = {k: vote(k) for k in keys}
aw = [k for k in keys if not any(ok[(c, k)] for c in range(8))]
st = Counter(); comp = {0: Counter(), 1: Counter()}; casc = Counter()
for k in aw:
    f = int(k[1] > 0); st[f] += 1
    L = O.diff(O.comp(T[0][k]['gold']), O.comp(T[V[k]][k]['pred_sql'])) or {'解析失败'}
    comp[f].update(L)
    if f: casc['上一轮池对' if ok[(V[(k[0], k[1] - 1)], (k[0], k[1] - 1))] else '上一轮池错'] += 1
print(f'train 池 8 链全错 {len(aw)} 轮(首轮 {st[0]} / 追问 {st[1]});追问中 上一轮池答对 {casc["上一轮池对"]} / 上一轮池错(级联){casc["上一轮池错"]}')
for f, nm in ((0, '首轮'), (1, '追问')):
    print(f'  {nm} 错误成分(投票答案相对 gold,可多个):', ', '.join(f'{x} {v}' for x, v in comp[f].most_common()))
