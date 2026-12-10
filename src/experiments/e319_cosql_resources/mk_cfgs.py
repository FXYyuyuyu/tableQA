#!/usr/bin/env python3
"""e319 配置:CoSQL train 全量 e055fp(无经验,同库排除,两半分到 8017 / 8018)与 CoSQL dev 重跑(换成 CoSQL train 建的资源)。"""
import json, os, sys, yaml
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path[:0] = [REPO, 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
X = 'src/experiments/e319_cosql_resources'; C = 'src/experiments/e316_paper_runs/cfg'
n = len(load_dialogues('cosql', 'train'))
for p, ids in (('a', list(range(0, n, 2))), ('b', list(range(1, n, 2)))):
    json.dump(ids, open(f'{X}/ids_{p}.json', 'w'))
    c = yaml.safe_load(open(f'{C}/cosql_p0.yaml', encoding='utf-8'))          # CoSQL e055fp,无经验
    c.update(run_name=f'e319t_e055fp_{p}', split='train', dialog_ids=f'{X}/ids_{p}.json', retrieval_exclude_same_db=True,
             base_url=f'http://localhost:{8017 if p == "a" else 8018}/v1')
    yaml.safe_dump(c, open(f'{X}/cfg/e319t_e055fp_{p}.yaml', 'w', encoding='utf-8'), allow_unicode=True, sort_keys=False)
spec = [('cosql_e055fp_lesson', 'e319c_e055fp_lesson', dict(lesson_bank=f'{X}/bank_cosql.jsonl'), 8017),
        ('cosql_chainrw', 'e319c_chainrw', dict(chainrw_rwdemos=f'{X}/bank_v2.jsonl'), 8018),
        ('cosql_a7', 'e319c_a7', dict(opfirst_catalog=f'{X}/catalog_cosql.json', opfirst_follow_catalog=f'{X}/triggers_cosql.json',
                                      opfirst_gate_pool=f'{X}/pool_map_e319.json'), 8017),
        ('cosql_a7', 'e319c_a7ng', dict(opfirst_catalog=f'{X}/catalog_cosql.json', opfirst_follow_catalog=f'{X}/triggers_cosql.json',
                                        opfirst_gate_pool=''), 8018)]
for src, run, upd, port in spec:
    c = yaml.safe_load(open(f'{C}/{src}.yaml', encoding='utf-8')); c.update(upd, run_name=run, base_url=f'http://localhost:{port}/v1')
    yaml.safe_dump(c, open(f'{X}/cfg/{run}.yaml', 'w', encoding='utf-8'), allow_unicode=True, sort_keys=False)
print(f'CoSQL train {n} 段;写出 2 个 train 配置与 4 个 CoSQL dev 配置')
