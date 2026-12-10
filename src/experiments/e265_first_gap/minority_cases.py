#!/usr/bin/env python3
"""e265:dev 8B 部署池首轮"多数票错、池里有正解"的轮 —— 列出 gold / 多数答案 / 正解所在链与票数,并按成分差分类。"""
import json, os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e248_ops_check', 'src/experiments/e249_how_oracle', 'src/experiments/e158_calibration_hints']
B = sys.argv[1] if len(sys.argv) > 1 else "8B"; sys.argv = sys.argv[:1] + ["dev"]
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR, opdiff as O, proj_j5 as PJ
PRE = {'4B': 'q4bs5_q4b_', '8B': 'e241_', '14B': 'q14bs5_q14b_', 'gpt-oss': 'oss3s5_oss3_'}[B]
CH = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
NM = ['e055fp', 'plan2', 'edit', 'e170', 'e005', 'A7', 'chainrw', 'compedit']
OK = {k: set(v) for k, v in json.load(open('src/experiments/e265_first_gap/ok_first.json')).items()}
C8 = [{str(t['dialog_id']): t for t in map(json.loads, open(f'src/runs/{PRE}{c}/traces.jsonl')) if t['turn_id'] == 0} for c in CH]
comp = Counter(); psh = Counter(); out = []
for k in sorted(C8[0], key=int):
    grp = defaultdict(list)
    for i, c in enumerate(C8):
        s = SR.sig(c[k]['pred_sql'] or '', c[k]['db_id'], 'sparc')
        if s is not None: grp[s].append(i)
    if not grp: continue
    w = max(grp, key=lambda s: (len(grp[s]), -min(grp[s]))); v = min(grp[w])
    okc = [i for i in range(8) if k in OK[f'{B}|{CH[i]}']]
    if v in okc or not okc: continue
    g = C8[0][k]['gold']; p = C8[v][k]['pred_sql']; cw = max((len(grp[s]) for s in grp if min(grp[s]) in okc or set(grp[s]) & set(okc)), default=0)
    L = O.diff(O.comp(g), O.comp(p)) or {'解析失败'}; key = '+'.join(sorted(L))
    if L <= {'S', 'A', 'SAME'}:
        gp, pp = PJ.proj(g), PJ.proj(p)
        key = 'S:' + ('?' if gp is None or pp is None else 'gold *' if '*' in gp and '*' not in pp else '预测 *' if '*' in pp and '*' not in gp
                      else '预测多列' if pp > gp else '预测少列' if pp < gp else '列不同')
    comp[key] += 1
    out.append((key, f'[{C8[0][k]["db_id"]}] {C8[0][k]["question"]}\n  gold: {g}\n  多数({len(grp[w])}票): {p}\n  正解链: {",".join(NM[i] for i in okc)}({cw}票) {C8[okc[0]][k]["pred_sql"]}'))
print(f'{B}:多数错且池有正解 {len(out)} 轮;成分:', dict(comp.most_common()))
with open(f'src/experiments/e265_first_gap/minority_{B}.txt', 'w') as f:
    for key, s in sorted(out): f.write(f'### {key}\n{s}\n')
