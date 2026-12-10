#!/usr/bin/env python3
"""e263 诊断:8 链简化多数票(结果签名)逐轮 e241 vs e263;按轮次 / 胜出票数分层;正确票数分布变化(同错是否增加)。"""
import json, os, sys
from collections import defaultdict, Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
CH = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
NEW = {'e224d_e170_fix': 'e263_own_e224d_e170_fix', 'e139_e005': 'e263_own_e139_e005', 'e224d_compedit_fix': 'e263_own_e224d_compedit_fix'}
L = lambda r: {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))}
OKJ = json.load(open('src/experiments/e263_own_bank_deploy/ok_chains.json'))
RUN = {'e241': [L(f'e241_{c}') for c in CH], 'e263': [L(f'e263_{NEW.get(c, c)}') for c in CH]}
OK = {r: [set(map(tuple, OKJ[f'{r}|{i}'])) for i in range(8)] for r in RUN}
keys = sorted(RUN['e241'][0], key=lambda k: (int(k[0]), k[1]))
res = {}
for r, T in RUN.items():
    out = {}
    for k in keys:
        grp = defaultdict(list)
        for i, t in enumerate(T):
            s = SR.sig(t[k]['pred_sql'] or '', t[k]['db_id'], 'sparc')
            if s is not None: grp[s].append(i)
        if not grp: out[k] = (False, 0, 0); continue
        w = max(grp, key=lambda s: (len(grp[s]), -min(grp[s])))
        nc = sum(1 for i in range(8) if (k[0], k[1]) in OK[r][i])
        out[k] = ((k[0], k[1]) in OK[r][min(grp[w])], len(grp[w]), nc)
    res[r] = out
for r in RUN:
    o = res[r]; n = len(keys)
    byt = defaultdict(lambda: [0, 0])
    for k in keys: b = byt[min(k[1], 3)]; b[0] += o[k][0]; b[1] += 1
    print(f'{r}:简化数票 {100*sum(o[k][0] for k in keys)/n:.2f} | 按轮 ' + ' '.join(f'T{t+1} {100*a/b:.1f}' for t, (a, b) in sorted(byt.items()))
          + f' | 正确票数分布 ' + str(sorted(Counter(o[k][2] for k in keys).items())))
a, b = res['e241'], res['e263']
w = [k for k in keys if b[k][0] and not a[k][0]]; l = [k for k in keys if a[k][0] and not b[k][0]]
print(f'e263 对 e241 赢/输 {len(w)}/{len(l)};按轮 赢 {Counter(min(k[1],3)+1 for k in w)} 输 {Counter(min(k[1],3)+1 for k in l)}')
print('输的轮 e241 正确票数→e263 正确票数:', Counter((a[k][2], b[k][2]) for k in l).most_common(10))
# 输的轮里,是哪些链从对变错
ch_flip = Counter()
for k in l:
    for i in range(8):
        if k in OK['e241'][i] and k not in OK['e263'][i]: ch_flip[CH[i]] += 1
print('输的轮里 由对变错的链:', ch_flip.most_common())
dlg = Counter()
for k in l: dlg[k[0]] += 1
print('输的轮集中在对话:', dlg.most_common(8), '涉及对话数', len(dlg))
