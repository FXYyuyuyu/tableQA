#!/usr/bin/env python3
"""引擎一致性检查:用 e216A 的 6 个 train 首轮提示(含曾出现偏差的轮)同时请求 8017 / 8018,要求输出与参考逐字一致。不一致则退出码 1。"""
import json, re, sys, requests
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = ['.', 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
import mtsql.planning.transition as T
cfg = RunConfig.from_yaml('src/runs/e216_e055fp_firstA/config.yaml'); pr = make_prompter(cfg)
A = {(t['dialog_id'], t['turn_id']): t for t in map(json.loads, open('src/runs/e216_e055fp_firstA/traces.jsonl'))}
s = requests.Session(); s.trust_env = False
norm = lambda x: ' '.join(re.sub(r'(?s)^.*</think>', '', x or '').split())
ok = True
for k in [('1', 0), ('4', 0), ('11', 0), ('21', 0), ('0', 0), ('2', 0)]:
    T._TLS.exclude_db = A[k]['db_id']; msgs = pr.build(A[k]['db_id'], [{'utterance': A[k]['question']}])
    def call(p): return s.post(f'http://localhost:{p}/v1/chat/completions', json=dict(model='Qwen3-8B', messages=msgs, temperature=0, max_tokens=4000), timeout=900).json()['choices'][0]['message']['content']
    with ThreadPoolExecutor(2) as ex: o = list(ex.map(call, (8017, 8018)))
    r = [norm(x) == norm(A[k]['response']) for x in o]; ok &= all(r); print(k, '8017', r[0], '8018', r[1])
print('引擎一致' if ok else '引擎不一致!'); sys.exit(0 if ok else 1)
