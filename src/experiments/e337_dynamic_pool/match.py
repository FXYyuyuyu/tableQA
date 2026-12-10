#!/usr/bin/env python3
"""按配置把 train 库与 dev 库的运行配对:用 RunConfig 默认值补全缺省键,忽略只影响 train 镜像的键。输出 match_<ds>.json。"""
import json, pickle, sys, dataclasses
sys.path.insert(0, 'src')
from mtsql.config import RunConfig
DEF = {f.name: (f.default if f.default is not dataclasses.MISSING else (f.default_factory() if f.default_factory is not dataclasses.MISSING else None))
       for f in dataclasses.fields(RunConfig)}
S = json.load(open('src/experiments/e337_dynamic_pool/run_scan.json'))
DROP = {'n_workers', 'out_root', 'dialog_ids', 'split', 'dataset', 'run_name', 'base_url', 'api_key_env', 'model', 'retrieval_exclude_same_db'}
norm = lambda v: None if v in (None, False, '', [], 0, 0.0, 'none') else v
def sig(r):
    c = {**DEF, **S[r]['cfg']}
    return json.dumps({k: norm(v) for k, v in sorted(c.items()) if k not in DROP and norm(v) is not None}, sort_keys=True, default=str)
DEP = {'sparc': (['e216_e055fp_firstA', 'e318t_plan1', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e318t_a7ng', 'e147_chainrw_v2'],
                 ['e316r_e215d_e055fp_lessonfirst', 'e318d_plan1', 'e316r_e139_edit', 'e316r_e224d_e170_fix', 'e316r_e139_e005', 'e313d_p5', 'e316r_e142_chainrw_bankv2']),
       'cosql': (['e326t_' + c for c in 'e055fp_lesson plan1 edit e170fix e005 a7ng chainrw'.split()],
                 ['e316c_e055fp_lesson', 'e318c_plan1', 'e316c_edit', 'e316c_e170fix', 'e316c_e005', 'e318c_a7ng', 'e316c_chainrw'])}
for ds in ('sparc', 'cosql'):
    tr = pickle.load(open(f'src/experiments/e337_dynamic_pool/lib_{ds}_train.pkl', 'rb'))['runs']
    dv = pickle.load(open(f'src/experiments/e337_dynamic_pool/lib_{ds}_dev.pkl', 'rb'))['runs']
    sd = {}
    for r in dv: sd.setdefault(sig(r), []).append(r)
    M = dict(zip(*DEP[ds]))   # 现役按槽位对应(train 镜像链与 dev 链配置有历史差异,沿用项目约定)
    for r in tr:
        if r in M: continue
        m = sd.get(sig(r))
        if m and not any(x in M.values() for x in m): M[r] = sorted(m)[0]
    json.dump(M, open(f'src/experiments/e337_dynamic_pool/match_{ds}.json', 'w'), indent=1)
    print(ds, f'train {len(tr)} dev {len(dv)} 配对 {len(M)}(含现役 7)')
    for a, b in M.items(): print('   ', a, '->', b)
