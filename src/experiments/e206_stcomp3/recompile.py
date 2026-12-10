#!/usr/bin/env python3
"""e206:编译器单表别名 bug 修复后,从已存轨迹的 STATE 离线重编译(各轮输入是上一轮 STATE 而非 SQL,轨迹不变)。用法:python recompile.py <源运行> <新运行>"""
import json, os, shutil, sys
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths, db_path, dataset_dir; bootstrap_paths()
from mtsql.gen import state_compile3 as SC3
from mtsql.gen.paradigms import _sc_json
from mtsql.gen.parser import structured_postprocess
import re
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(f'src/runs/{dst}', exist_ok=True); shutil.copy(f'src/runs/{src}/config.yaml', f'src/runs/{dst}/config.yaml')
n = ch = fail = 0
with open(f'src/runs/{dst}/traces.jsonl', 'w', encoding='utf-8') as f:
    for l in open(f'src/runs/{src}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); n += 1
        txt = re.sub(r'(?s)<think>.*?</think>', '', t['response'] or '')
        st, _ = _sc_json(txt)
        try: sql = SC3.compile_state(st, SC3.load_schema(os.path.join(dataset_dir('sparc'), 'tables.json'), t['db_id'])) if st else ''
        except Exception: sql = ''
        if not sql: sql = 'SELECT_COMPILE_FAILED'; fail += 1
        new = structured_postprocess('SQL: ' + sql, db_path('sparc', t['db_id'], testsuite=True))
        ch += new != t['pred_sql']; t['pred_sql'] = new
        f.write(json.dumps(t, ensure_ascii=False) + '\n')
print(f'{n} 轮,SQL 改变 {ch},编译失败 {fail}')
