#!/usr/bin/env python3
"""e321(修复写回)对 e320 统一 sql(唯一差别 = 写回),复刻栈(sel.select 不剪枝、无路由)。另记写回 / 替换 / 撤 SQL / 报错的作用面。"""
import json, os, sys
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e316_paper_runs']
import sel as S
import p0_core as P
import numpy as np
ES = P.ES
DNG = ['e316r_e215d_e055fp_lessonfirst', 'e316r_e139_plan2', 'e316r_e139_edit', 'e316r_e224d_e170_fix', 'e316r_e139_e005', 'e313d_p5', 'e316r_e142_chainrw_bankv2', 'e312d_p7']
CNG = ['e316c_e055fp_lesson', 'e316c_plan2', 'e316c_edit', 'e316c_e170fix', 'e316c_e005', 'e318c_a7ng', 'e316c_chainrw', 'e316c_compedit']
TNG = list(S.CH['train']); TNG[5] = 'e318t_a7ng'
ROUTE = 'src/runs/e140_route_det/traces.jsonl'


def surface(runs):
    c = Counter(); n = 0; votes = Counter()
    for r in runs:
        for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l)
            if t['turn_id'] == 0: continue
            n += 1; c['写回'] += bool(t.get('repair_wb')); c['替换'] += bool(t.get('consensus_replaced')); c['撤SQL'] += bool(t.get('withheld'))
            c['报错'] += t['exec']['status'] != 'ok'; c['5000行'] += (t['exec'].get('n_rows') or 0) >= 5000
            if r == runs[0]: votes[t.get('pool_votes') or 0] += 1
    return ' '.join(f'{k} {100*v/n:.1f}%' for k, v in c.items()) + ' | 上一轮最大簇票数分布 ' + ' '.join(f'{k}:{v}' for k, v in sorted(votes.items()))


for nm, sp, A_, B_, route in (('SParC dev', 'dev', ('e320ds_s_', 'e320dss'), ('e321ds_', 'e321dss_r'), ROUTE, ),
                               ('CoSQL', 'dev', ('e320cs_s_', 'e320css'), ('e321cs_', 'e321css_r'), None),
                               ('train 镜像', 'train', ('e320ts_s_', 'e320tss'), ('e321ts_', 'e321tss_r'), None)):
    pool = {'SParC dev': DNG, 'CoSQL': CNG, 'train 镜像': TNG}[nm]
    load = lambda pre, tag: (ES.label(S.prepare('train', runs=[pre + c for c in pool], tag=tag)) if sp == 'train'
                             else S.prepare('dev', route, runs=[pre + c for c in pool], tag=tag))
    Ta, Tb = load(*A_), load(*B_)
    assert [(t['did'], t['tid']) for t in Ta] == [(t['did'], t['tid']) for t in Tb]
    qa = np.array([bool(S.select(t, prune=False, use_route=False)['ok']) for t in Ta])
    qb = np.array([bool(S.select(t, prune=False, use_route=False)['ok']) for t in Tb])
    ma, mb = P.metr(Ta, qa), P.metr(Tb, qb); w = P.wl(Ta, qa, qb)
    print(f'== {nm}')
    print(f'  e320 统一 sql   {P.fmt(ma)}')
    print(f'  e321 +修复写回  {P.fmt(mb)}')
    print(f'  Δ QM {mb["QM"]-ma["QM"]:+.2f} IM {mb["IM"]-ma["IM"]:+.2f};轮 赢/输 {w[0]}/{w[1]},段 {w[2]}/{w[3]}')
    print('  e321 作用面(追问链-轮):', surface([B_[0] + c for c in pool]), flush=True)
