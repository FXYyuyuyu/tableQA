#!/usr/bin/env python3
"""e316 P4(跨基座)准备。冻结配置原样(只改 run_name / model / base_url;不加 asm_exec_fallback 等新开关),A7 门控池改为同基座其余 7 链(不混模型)。
cfgs <M> <服务名> <tp2 0|1>:写 cfg/p4/<M>_<链>.yaml,运行名 <M>f_<链>;非 TP2 时端口按槽号奇偶分到 8017 / 8018,TP2 全部 8017。
poolmap <M>:由同基座 7 条链(槽序,不含 A7)建 A7 门控池映射 pool_map_<M>.json(键 = 库 \\x1f 截至该轮的问句序列)。"""
import json, os, sys, yaml
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO); sys.path[:0] = [REPO, 'src']
E = 'src/experiments/e316_paper_runs'
CH = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e312d_p7']
A7 = 'e179d_opfirst_a7'
cmd, M = sys.argv[1], sys.argv[2]
if cmd == 'cfgs':
    NAME, TP = sys.argv[3], sys.argv[4] == '1'
    os.makedirs(f'{E}/cfg/p4', exist_ok=True)
    for i, c in enumerate(CH):
        cfg = yaml.safe_load(open(f'src/runs/{c}/config.yaml', encoding='utf-8'))
        cfg.update(run_name=f'{M}f_{c}', model=NAME, base_url=f'http://localhost:{8017 if TP else 8017 + i % 2}/v1')
        if c == A7: cfg['opfirst_gate_pool'] = f'{E}/pool_map_{M}.json'
        yaml.safe_dump(cfg, open(f'{E}/cfg/p4/{M}_{c}.yaml', 'w', encoding='utf-8'), allow_unicode=True, sort_keys=False)
    print(f'{M}:写出 8 个配置')
else:
    from mtsql.common import bootstrap_paths; bootstrap_paths()
    from mtsql.data.loader import load_dialogues
    D = load_dialogues('sparc', 'dev'); T = {}; others = [c for c in CH if c != A7]
    for c in others:
        for l in open(f'src/runs/{M}f_{c}/traces.jsonl', encoding='utf-8'):
            t = json.loads(l); T[(c, int(t['dialog_id']), int(t['turn_id']))] = t['pred_sql'] or ''
    Mp = {}
    for i, d in enumerate(D):
        it = d['interaction']
        for j in range(len(it)):
            Mp[d['database_id'] + '\x1f' + '\x1f'.join(x['utterance'] for x in it[:j + 1])] = [T[(c, i, j)] for c in others]
    json.dump(Mp, open(f'{E}/pool_map_{M}.json', 'w'), ensure_ascii=False); print(f'{M}:A7 门控池映射 {len(Mp)} 键')
