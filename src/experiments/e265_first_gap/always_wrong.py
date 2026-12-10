#!/usr/bin/env python3
"""e265:dev 首轮"四基座 32 条链 + 裸模型全错"的轮,按成分差(相对 gold,取 8B 池多数)分类;并统计各基座池"多数票错但池里有正解"的可翻盘轮。"""
import json, os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e248_ops_check', 'src/experiments/e249_how_oracle',
                'src/experiments/e158_calibration_hints']
sys.argv = sys.argv[:1] + ['dev']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR, opdiff as O, proj_j5 as PJ
OK = json.load(open('src/experiments/e265_first_gap/ok_first.json'))
CH = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
T = {str(t['dialog_id']): t for t in map(json.loads, open('src/runs/e241_e215d_e055fp_lessonfirst/traces.jsonl')) if t['turn_id'] == 0}
C8 = [{str(t['dialog_id']): t for t in map(json.loads, open(f'src/runs/e241_{c}/traces.jsonl')) if t['turn_id'] == 0} for c in CH]
anyok = set().union(*map(set, OK.values()))
bases = sorted({k.split('|')[0] for k in OK})
chain_ok = {b: set().union(*[set(v) for k, v in OK.items() if k.startswith(b + '|') and k.split('|')[1] in CH]) for b in bases}
never = [k for k in T if k not in anyok]
print(f'dev 首轮 422;所有基座所有运行都错 {len(never)};各基座 pass@8:' + ' '.join(f'{b} {len(chain_ok[b])}' for b in bases))
comp = Counter(); psh = Counter(); ex = defaultdict(list)
for k in never:
    grp = defaultdict(list)
    for i, c in enumerate(C8):
        s = SR.sig(c[k]['pred_sql'] or '', T[k]['db_id'], 'sparc')
        if s is not None: grp[s].append(i)
    v = min(grp[max(grp, key=lambda s: (len(grp[s]), -min(grp[s])))]) if grp else 0
    p = C8[v][k]['pred_sql']; g = T[k]['gold']
    L = O.diff(O.comp(g), O.comp(p)) or {'解析失败'}
    key = '+'.join(sorted(L)); comp[key] += 1
    if L <= {'S', 'A', 'SAME'}:
        gp, pp = PJ.proj(g), PJ.proj(p)
        t = ('解析失败' if gp is None or pp is None else 'gold *' if '*' in gp and '*' not in pp else '预测 *' if '*' in pp and '*' not in gp
             else '预测多列' if pp > gp else '预测少列' if pp < gp else '列不同')
        psh[t] += 1; key = 'S:' + t
    ex[key].append((T[k]['db_id'], T[k]['question'], g, p))
print('成分差分布:', dict(comp.most_common()))
print('只差投影细分:', dict(psh.most_common()))
print('库分布:', Counter(T[k]['db_id'] for k in never).most_common(8))
with open('src/experiments/e265_first_gap/always_wrong_cases.txt', 'w') as f:
    for key, L in sorted(ex.items(), key=lambda x: -len(x[1])):
        f.write(f'### {key} ({len(L)})\n')
        for db, q, g, p in L: f.write(f'[{db}] {q}\n  gold: {g}\n  pred: {p}\n')
