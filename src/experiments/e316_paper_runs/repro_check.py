#!/usr/bin/env python3
"""e316 复现核对(真重生成,不是同步运行器的重放):各运行用其 config.yaml 在当前代码 + 当前引擎上重跑前 N 段(子进程 python -m mtsql),
与原运行逐字比较 pred_sql 与 response。用法:repro_check.py <运行名,逗号分隔> [N=3];退出码 0 = 全部逐字相同。"""
import json, os, subprocess, sys, yaml
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO)
E = 'src/experiments/e316_paper_runs'; PY = sys.executable
RUNS = sys.argv[1].split(','); N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
os.makedirs(f'{E}/cfg/repro', exist_ok=True); procs = {}
for r in RUNS:
    cfg = yaml.safe_load(open(f'src/runs/{r}/config.yaml', encoding='utf-8'))
    cfg.update(run_name=f'e316rp_{r}', max_dialogs=N)
    p = f'{E}/cfg/repro/{r}.yaml'; yaml.safe_dump(cfg, open(p, 'w', encoding='utf-8'), allow_unicode=True, sort_keys=False)
    if os.path.exists(f'src/runs/e316rp_{r}/traces.jsonl'): os.remove(f'src/runs/e316rp_{r}/traces.jsonl')
    for f in ('done.json', 'done.txt'):
        if os.path.exists(f'src/runs/e316rp_{r}/{f}'): os.remove(f'src/runs/e316rp_{r}/{f}')
    procs[r] = subprocess.Popen([PY, '-m', 'mtsql', '--config', p], stdout=open(f'{E}/cfg/repro/{r}.log', 'w'), stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONPATH='src:.'))
ok_all = True
for r, p in procs.items():
    p.wait()
    load = lambda x: {(str(t['dialog_id']), int(t['turn_id'])): t for t in map(json.loads, open(f'src/runs/{x}/traces.jsonl', encoding='utf-8'))}
    new, old = load(f'e316rp_{r}'), load(r)
    s_sql = sum(new[k]['pred_sql'] == old[k]['pred_sql'] for k in new); s_all = sum(new[k]['pred_sql'] == old[k]['pred_sql'] and new[k]['response'] == old[k]['response'] for k in new)
    ok_all &= s_all == len(new) and len(new) > 0
    print(f'  {r:<32} 前 {N} 段:回复逐字相同 {s_all}/{len(new)},SQL 相同 {s_sql}/{len(new)}', flush=True)
print('复现核对:' + ('全部逐字相同' if ok_all else '有差异'), flush=True)
sys.exit(0 if ok_all else 1)
