#!/usr/bin/env python3
"""e265:首轮 `SELECT *` 习惯 —— gold 与池(简化多数票代表)在 train 镜像 / dev 上的使用率,按库;以及各链写 * 的比例。"""
import json, os, sys
from collections import defaultdict, Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e158_calibration_hints', 'src/experiments/e249_how_oracle']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR, proj_j5 as PJ
star = lambda s: (lambda p: p is not None and '*' in p)(PJ.proj(s or ''))
POOL = {'train': ('e247t5_', ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit']),
        'dev': ('e241_', ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix'])}
NM = ['e055fp', 'plan2', 'edit*', 'e170', 'e005*', 'A7', 'chainrw', 'compedit']
for sp, (pre, ch) in POOL.items():
    C = [{str(t['dialog_id']): t for t in map(json.loads, open(f'src/runs/{pre}{c}/traces.jsonl')) if t['turn_id'] == 0} for c in ch]
    keys = list(C[0]); gs = {k: star(C[0][k]['gold']) for k in keys}
    rep = {}
    for k in keys:
        grp = defaultdict(list)
        for i, c in enumerate(C):
            s = SR.sig(c[k]['pred_sql'] or '', c[k]['db_id'], 'sparc')
            if s is not None: grp[s].append(i)
        rep[k] = C[min(grp[max(grp, key=lambda s: (len(grp[s]), -min(grp[s])))])][k]['pred_sql'] if grp else C[0][k]['pred_sql']
    ps = {k: star(rep[k]) for k in keys}
    n = len(keys); both = sum(gs[k] and ps[k] for k in keys)
    print(f'{sp}:首轮 {n};gold 写 * {100*sum(gs.values())/n:.1f}% | 池代表写 * {100*sum(ps.values())/n:.1f}% | gold*·池列名 {sum(gs[k] and not ps[k] for k in keys)} / 池*·gold 列名 {sum(ps[k] and not gs[k] for k in keys)}')
    print('   各链写 *:', ' '.join(f'{NM[i]} {100*sum(star(c[k]["pred_sql"]) for k in keys)/n:.1f}%' for i, c in enumerate(C)))
    by = defaultdict(list)
    for k in keys: by[C[0][k]['db_id']].append(gs[k])
    r = sorted((100 * sum(v) / len(v), db, len(v)) for db, v in by.items() if len(v) >= 8)
    print(f'   gold * 率按库(≥8 段):' + ', '.join(f'{db} {x:.0f}%' for x, db, m in r[-6:]) + f' …… 最低 {r[0][1]} {r[0][0]:.0f}%')
