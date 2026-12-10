import json, os, re, sys, difflib
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
T = {(t['dialog_id'], t['turn_id']): t for t in (json.loads(l) for l in open('src/runs/e215d_e055fp_lessonfirst/traces.jsonl'))}
c0 = RunConfig.from_yaml('src/experiments/e218_follow_bank/dev_e055fp.yaml'); c0.lesson_bank_follow = ''; P0 = make_prompter(c0)
c1 = RunConfig.from_yaml('src/experiments/e218_follow_bank/dev_e055fp.yaml'); c1.lesson_bank_follow = ''; c1.lesson_ctx_bank = 'src/experiments/e226_follow_reflect/bank_final.jsonl'; P1 = make_prompter(c1)
for d in ('7', '30'):
    I = [{'utterance': T[(d, 0)]['question'], 'query': re.sub(r'(?s)^.*</think>', '', T[(d, 0)]['response']).strip()}, {'utterance': T[(d, 1)]['question']}]
    a = P0.build(T[(d, 1)]['db_id'], I)[-1]['content']; b = P1.build(T[(d, 1)]['db_id'], I)[-1]['content']
    print(f'===== 对话 {d}:{T[(d,0)]["question"]} → {T[(d,1)]["question"]}\n' + '\n'.join(difflib.unified_diff(a.split('\n'), b.split('\n'), lineterm='', n=0)))
