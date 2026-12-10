#!/usr/bin/env python3
"""e340:think 预填链的配置。基座 = 现役 P3(e170fix;留一影响最小、与 P0 错同答最高的槽),只加预填,其余不变。train:SParC a/b + CoSQL 600 段;dev:SParC a/b + CoSQL dev。"""
import yaml
D = 'src/experiments/e340_error_targeted/cfg'; E = 'src/experiments/e335_flow_paradigms/cfg'
TR = ('src/runs/e170_shapefirst_vhfollow/config.yaml', 'src/runs/e170_shapefirst_vhfollow/config.yaml', 'src/runs/e326t_e170fix/config.yaml')
DV = ('src/runs/e316r_e224d_e170_fix/config.yaml', 'src/runs/e316r_e224d_e170_fix/config.yaml', 'src/runs/e316c_e170fix/config.yaml')
LIT = ("Okay, let me read the question word by word and work out the plainest query that answers exactly what it asks, nothing more. "
       "I should not add a table or join the answer does not need, a filter the question does not state, DISTINCT or tie handling it does not ask for, a sort direction it does not give, or a column it does not request. Now, ")
INH = ("Okay, this is a follow-up. Let me first write down what the previous query does: its tables and joins, its filters, its grouping, its ordering and limit, and its output columns. "
       "Then, for each of these, I will ask whether the new question really changes it. Whatever the new question does not change stays exactly as it was. So, the previous query ")
VAL = ("Okay, first the literal values in the question: names, codes, categories, numbers. For each one, which column actually stores values like this? "
       "I should go by the sample values in the schema, not by what a column name suggests, and if a column in the main table already holds it, I do not need to join another table to reach a similar column. ")
ALT = ("Okay, this question could be read in more than one way. Let me first state the two most different readings, then see which one fits the exact words of the question and the conversation better, and only then write the SQL. Reading 1: ")
VAL2 = ("I will check only filter values explicitly mentioned in this question. If there are none, I will skip value linking. "
        "For each explicit value, I will use a matching database example when available; otherwise I will use the schema and dialogue without guessing from unrelated rows. Then I will write the SQL. ")
ALT2 = ("I will first check whether the current question really permits two SQL interpretations. If it does, I will choose using the most recent dialogue referent and the question's explicit constraints. "
        "If it does not, I will use the direct reading. Then I will write the SQL. ")
C = {'pf_lit': dict(think_prefill=LIT, think_prefill_follow=LIT), 'pf_inh': dict(think_prefill='', think_prefill_follow=INH),
     'pf_val': dict(think_prefill=VAL, think_prefill_follow=VAL), 'pf_alt': dict(think_prefill=ALT, think_prefill_follow=ALT),
     'pf_val2': dict(think_prefill=VAL2, think_prefill_follow=VAL2, value_hints_scope='all'),
     'pf_alt2': dict(think_prefill=ALT2, think_prefill_follow=ALT2),
     'pf_litinh': dict(think_prefill=LIT, think_prefill_follow=INH + 'Also, I should not add anything the question does not ask for. ')}
ids = {k: yaml.safe_load(open(f'{E}/s_subgoal_th_{k}.yaml'))['dialog_ids'] for k in 'ab'}
idd = {'a': 'src/experiments/e334_witness_chain/ids_spdev_a.json', 'b': 'src/experiments/e334_witness_chain/ids_spdev_b.json'}
import os; os.makedirs(D, exist_ok=True)
for nm, ov in C.items():
    for tag, pre, b, idk, IDS, ex in (('s_a', 'e340s_', TR[0], 'a', ids, True), ('s_b', 'e340s_', TR[1], 'b', ids, True), ('c', 'e340t_', TR[2], None, None, True),
                                      ('sd_a', 'e340sd_', DV[0], 'a', idd, False), ('sd_b', 'e340sd_', DV[1], 'b', idd, False), ('cd', 'e340cd_', DV[2], None, None, False)):
        y = yaml.safe_load(open(b)); y.update(ov)
        y['run_name'] = pre + nm + (f'_{idk}' if idk else '')
        if idk: y['dialog_ids'] = IDS[idk]
        y['base_url'] = 'http://localhost:PORT/v1'; y['n_workers'] = 4 if nm in ('pf_val2', 'pf_alt2') else 16; y['max_dialogs'] = 0
        if ex: y['retrieval_exclude_same_db'] = True
        yaml.safe_dump(y, open(f'{D}/{tag}_{nm}.yaml', 'w'), allow_unicode=True, sort_keys=False)
print(list(C))
