import json, os, re, sys, difflib
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
T = {(t['dialog_id'], t['turn_id']): t for t in (json.loads(l) for l in open('src/runs/e215d_e055fp_lessonfirst/traces.jsonl'))}
def P(path):
    c = RunConfig.from_yaml(path); return make_prompter(c)
base = RunConfig.from_yaml('src/experiments/e218_follow_bank/dev_e055fp.yaml'); base.lesson_bank_follow = ''; P0 = make_prompter(base)
d, j = '7', 1
I = [{'utterance': T[(d, 0)]['question'], 'query': re.sub(r'(?s)^.*</think>', '', T[(d, 0)]['response']).strip()}, {'utterance': T[(d, j)]['question']}]
a = P0.build(T[(d, j)]['db_id'], I)[-1]['content']
for nm in ('dev_F3', 'dev_fixed'):
    b = P(f'src/experiments/e225_follow_form/{nm}.yaml').build(T[(d, j)]['db_id'], I)[-1]['content']
    print(f'===== {nm}\n' + '\n'.join(difflib.unified_diff(a.split('\n'), b.split('\n'), lineterm='', n=0)))
