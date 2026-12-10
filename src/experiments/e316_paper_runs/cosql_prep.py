#!/usr/bin/env python3
"""e316 P2b:CoSQL 冻结配置全部重跑的准备。
cfgs:由 e220 配置(与冻结配置逐项相同,见 README)生成 cfg/cosql_<链>.yaml,运行名 e316c_<链>;A7 的门控池改为本池其余 7 链。
poolmap:由 7 条新跑的链(槽序,不含 A7)建 A7 门控池映射(键 = 库 \\x1f 截至该轮的问句序列,值 = 其余 7 链该轮答案),与同步运行中 A7 读实时池的语义一致。
用法:cosql_prep.py cfgs | poolmap"""
import json, os, sys, yaml
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path[:0] = [REPO, 'src']
E = 'src/experiments/e316_paper_runs'; MAP = f'{E}/pool_map_cosql_frozen.json'
OTHERS = ['e055fp_lesson', 'plan2', 'edit', 'e170fix', 'e005', 'chainrw', 'compedit']
if sys.argv[1] == 'cfgs':
    for c in ['e055fp_lesson', 'plan2', 'edit', 'e005', 'a7', 'chainrw', 'compedit']:
        cfg = yaml.safe_load(open(f'src/experiments/e220_cosql/cfg/{c}.yaml', encoding='utf-8'))
        cfg['run_name'] = f'e316c_{c}'
        if c == 'a7': cfg['opfirst_gate_pool'] = MAP
        yaml.safe_dump(cfg, open(f'{E}/cfg/cosql_{c}.yaml', 'w', encoding='utf-8'), allow_unicode=True, sort_keys=False)
    print('写出 7 个 CoSQL 配置(槽 3 用已有 cfg/cosql_e170fix.yaml)')
else:
    from mtsql.common import bootstrap_paths; bootstrap_paths()
    from mtsql.data.loader import load_dialogues
    D = load_dialogues('cosql', 'dev'); T = {}
    for c in OTHERS:
        for l in open(f'src/runs/e316c_{c}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); T[(c, int(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
    M = {}
    for i, d in enumerate(D):
        it = d['interaction']
        for j in range(len(it)):
            M[d['database_id'] + '\x1f' + '\x1f'.join(x['utterance'] for x in it[:j + 1])] = [T[(c, i, j)] for c in OTHERS]
    json.dump(M, open(MAP, 'w'), ensure_ascii=False); print(f'A7 门控池映射 {len(M)} 键 → {MAP}')
