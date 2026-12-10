#!/usr/bin/env python3
"""e222 J7:同一 dev 追问轮,e215 提示 vs 首轮化第二遍提示(只多"重述 + 经验块")。"""
import json, os, re, sys, difflib
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.gen.structured import _lesson_block
cfg = RunConfig.from_yaml('src/experiments/e218_follow_bank/dev_e055fp.yaml'); cfg.lesson_bank_follow = ''
pr = make_prompter(cfg)
T = {(t['dialog_id'], t['turn_id']): t for t in (json.loads(l) for l in open('src/runs/e215d_e055fp_lessonfirst/traces.jsonl'))}
d, j = sys.argv[1] if len(sys.argv) > 1 else '7', 1
t0, t1 = T[(d, 0)], T[(d, j)]
inter = [{'utterance': t0['question'], 'query': re.sub(r'(?s)^.*</think>', '', t0['response']).strip()}, {'utterance': t1['question']}]
a = pr.build(t1['db_id'], inter)[-1]['content']
intent = re.search(r'(?im)^\s*INTENT\s*:\s*(.+)$', re.sub(r'(?s)^.*</think>', '', t1['response'])).group(1).strip()
inter[-1]['_intent_lesson'] = 'The current question, restated on its own: ' + intent + '\n' + _lesson_block(cfg.lesson_bank, t1['db_id'], '', intent, 3)
b = pr.build(t1['db_id'], inter)[-1]['content']
print('\n'.join(l for l in difflib.unified_diff(a.split('\n'), b.split('\n'), lineterm='', n=1)))
