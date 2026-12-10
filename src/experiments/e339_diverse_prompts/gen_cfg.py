#!/usr/bin/env python3
"""e339:生成各候选的 train 配置。SParC a/b 两半(与 e334/e335 同 ids,合并基准 e247t5_e147_plan2)+ CoSQL 600 段。端口由 run_lane.sh 用 --set 覆盖不了,这里写占位,运行时 sed。"""
import yaml, sys
D = 'src/experiments/e339_diverse_prompts/cfg'; E = 'src/experiments/e335_flow_paradigms/cfg'
FLOW = (f'{E}/s_subgoal_th_a.yaml', f'{E}/s_subgoal_th_b.yaml', f'{E}/c_subgoal_th.yaml')
PL = ('src/runs/e318t_plan1/config.yaml', 'src/runs/e318t_plan1/config.yaml', 'src/runs/e326t_plan1/config.yaml')
P0 = ('src/runs/e216_e055fp_firstA/config.yaml', 'src/runs/e216_e055fp_firstA/config.yaml', 'src/runs/e326t_e055fp_lesson/config.yaml')
CB = 'src/experiments/e339_diverse_prompts/contrast_bank_final.jsonl'
NT = dict(think=False, max_tokens=2000)
C = {'decomp_th': (FLOW, dict(gen_mode='decomp')), 'decomp_nt': (FLOW, dict(gen_mode='decomp', **NT)),
     'schemag_th': (FLOW, dict(gen_mode='schemag', schema_profile=True)), 'schemag_nt': (FLOW, dict(gen_mode='schemag', schema_profile=True, **NT)),
     'cte_th': (FLOW, dict(gen_mode='ctefirst')), 'cte_nt': (FLOW, dict(gen_mode='ctefirst', **NT)),
     'zh_th': (FLOW, dict(gen_mode='zh')), 'zh_nt': (FLOW, dict(gen_mode='zh', **NT)),
     'plan1mv': (PL, dict(schema_mode='mschema', schema_shuffle=True)),
     'contrast': (P0, dict(lesson_bank=CB, lesson_k=2, lesson_scope='all'))}
ids = {k: yaml.safe_load(open(f'{E}/s_subgoal_th_{k}.yaml'))['dialog_ids'] for k in 'ab'}
for nm, (base, ov) in C.items():
    for tag, pre, b, idk in (('s_a', 'e339s_', base[0], 'a'), ('s_b', 'e339s_', base[1], 'b'), ('c', 'e339t_', base[2], None)):
        y = yaml.safe_load(open(b)); y.update(ov)
        y['run_name'] = pre + nm + (f'_{idk}' if idk else '')
        if idk: y['dialog_ids'] = ids[idk]
        y['base_url'] = 'http://localhost:PORT/v1'; y['n_workers'] = 16; y['retrieval_exclude_same_db'] = True; y['max_dialogs'] = 0
        yaml.safe_dump(y, open(f'{D}/{tag}_{nm}.yaml', 'w'), allow_unicode=True, sort_keys=False)
print(list(C))
# dev 配置:SParC 两半(ids_spdev_a/b,合并基准 e313b_e139_plan2)+ CoSQL dev
E2 = {'FLOW': (f'{E}/sd_subgoal_th_a.yaml', f'{E}/sd_subgoal_th_b.yaml', f'{E}/cd_subgoal_th.yaml'),
      'PL': ('src/runs/e318d_plan1/config.yaml', 'src/runs/e318d_plan1/config.yaml', 'src/runs/e318c_plan1/config.yaml'),
      'P0': ('src/runs/e316r_e215d_e055fp_lessonfirst/config.yaml', 'src/runs/e316r_e215d_e055fp_lessonfirst/config.yaml', 'src/runs/e316c_e055fp_lesson/config.yaml')}
BN = {id(FLOW): 'FLOW', id(PL): 'PL', id(P0): 'P0'}
idd = {'a': 'src/experiments/e334_witness_chain/ids_spdev_a.json', 'b': 'src/experiments/e334_witness_chain/ids_spdev_b.json'}
for nm, (base, ov) in C.items():
    bd = E2[BN[id(base)]]
    for tag, pre, b, idk in (('sd_a', 'e339sd_', bd[0], 'a'), ('sd_b', 'e339sd_', bd[1], 'b'), ('cd', 'e339cd_', bd[2], None)):
        y = yaml.safe_load(open(b)); y.update(ov)
        y['run_name'] = pre + nm + (f'_{idk}' if idk else '')
        if idk: y['dialog_ids'] = idd[idk]
        y['base_url'] = 'http://localhost:PORT/v1'; y['n_workers'] = 16; y['max_dialogs'] = 0
        yaml.safe_dump(y, open(f'{D}/{tag}_{nm}.yaml', 'w'), allow_unicode=True, sort_keys=False)
