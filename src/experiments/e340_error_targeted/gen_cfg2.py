#!/usr/bin/env python3
"""e340 第 2 点:首轮筛选配置。基座 = P0,只跑每段对话首轮(first_turn_only),对照 P0 首轮。"""
import yaml, json
D = 'src/experiments/e340_error_targeted/cfg'; E = 'src/experiments/e340_error_targeted'; Z = 'src/experiments/e334_witness_chain'
TR = {'s': 'src/runs/e216_e055fp_firstA/config.yaml', 't': 'src/runs/e326t_e055fp_lesson/config.yaml'}
ids = json.load(open(yaml.safe_load(open(TR['s']))['dialog_ids']))
json.dump(ids, open(f'{E}/ids_sptr_all.json', 'w'))
for tag, ds in (('s', 'sparc'), ('t', 'cosql')):
    C = {'ft_lesson': dict(lesson_bank=f'{E}/bank_clean.jsonl'), 'ft_demo': dict(demo_drop=f'{E}/drop_clean_{ds}.json'),
         'ft_both': dict(lesson_bank=f'{E}/bank_clean.jsonl', demo_drop=f'{E}/drop_clean_{ds}.json'),
         'ft_con2': dict(lesson_bank=f'{E}/contrast2_bank_reviewed.jsonl', lesson_k=3, lesson_scope='first')}
    for nm, ov in C.items():
        y = yaml.safe_load(open(TR[tag])); y.update(ov); y['run_name'] = f'e340{tag}_{nm}'; y['first_turn_only'] = True
        y['base_url'] = 'http://localhost:PORT/v1'; y['n_workers'] = 4; y['max_dialogs'] = 0; y['retrieval_exclude_same_db'] = True
        if tag == 's': y['dialog_ids'] = f'{E}/ids_sptr_all.json'
        yaml.safe_dump(y, open(f'{D}/{tag}_{nm}.yaml', 'w'), allow_unicode=True, sort_keys=False)
print('ok')
