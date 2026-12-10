#!/usr/bin/env python3
"""e316 P2 前置:CoSQL 复用核对 —— e220c_* 七条链(配置与冻结配置逐项相同)在当前引擎上重跑前 3 段,须与原运行逐字相同才复用。
各链独立子进程(python -m mtsql),A7 的门控读其配置里的池文件(与原运行同),不受本池组成影响。退出码 0 = 全部逐字相同。"""
import json, os, subprocess, sys, yaml
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO)
E = 'src/experiments/e316_paper_runs'; PY = sys.executable; N = 3
CH = ['e055fp_lesson', 'plan2', 'edit', 'e005', 'a7', 'chainrw', 'compedit']
os.makedirs(f'{E}/cfg/chk', exist_ok=True); procs = {}
for c in CH:
    cfg = yaml.safe_load(open(f'src/experiments/e220_cosql/cfg/{c}.yaml', encoding='utf-8'))
    cfg.update(run_name=f'e316chk_{c}', max_dialogs=N)
    p = f'{E}/cfg/chk/{c}.yaml'; yaml.safe_dump(cfg, open(p, 'w', encoding='utf-8'), allow_unicode=True, sort_keys=False)
    procs[c] = subprocess.Popen([PY, '-m', 'mtsql', '--config', p], stdout=open(f'{E}/cfg/chk/{c}.log', 'w'), stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONPATH='src:.'))
ok_all = True
for c, p in procs.items():
    p.wait()
    load = lambda r: {(str(t['dialog_id']), int(t['turn_id'])): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'))}
    new, old = load(f'e316chk_{c}'), load(f'e220c_{c}')
    same = sum(new[k]['pred_sql'] == old[k]['pred_sql'] and new[k]['response'] == old[k]['response'] for k in new)
    ok_all &= same == len(new) and len(new) > 0
    print(f'  e220c_{c:<14} 前 {N} 段逐字相同 {same}/{len(new)}', flush=True)
print('CoSQL 复用核对:' + ('全部逐字相同,复用 e220c_*' if ok_all else '有差异,不复用'), flush=True)
sys.exit(0 if ok_all else 1)
