#!/usr/bin/env python3
"""J7:截获结果先行链在一个追问轮发出的提示(不调用模型)。"""
import json, os, sys
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.data.loader import load_dialogues
from mtsql.state.dialogue import DialogueState
from mtsql.state import sql_state as S
from mtsql.gen import paradigms as P
cfg = RunConfig.from_yaml('src/experiments/e200_resfirst/e200_train.yaml'); pr = make_prompter(cfg)
D = load_dialogues('sparc', 'train'); ids = json.load(open(cfg.dialog_ids)); D = [D[i] for i in ids]
orig = {}
for l in open('src/runs/e147_plan2/traces.jsonl', encoding='utf-8'):
    t = json.loads(l); orig[(t['dialog_id'], t['turn_id'])] = t
class Stop(Exception): pass
class L:
    def chat(self, m, **k): print(m[0]['content'][:300], '\n......\n', m[1]['content'][-1800:]); raise Stop()
i = int(sys.argv[1]) if len(sys.argv) > 1 else 346
d = D[i]; st = DialogueState(dialog_id=str(i), db_id=d['database_id'])
for j in range(2):
    t = orig[(str(i), j)]; st.commit(j, t['question'], 'SELECT T2.name FROM genres AS T1 JOIN tracks AS T2 ON T1.id = T2.genre_id WHERE T1.name = "Rock"' if False else t['pred_sql'], t['response'], S.extract(t['pred_sql']))
try: P.resfirst(cfg, L(), pr, st, d['database_id'], d['interaction'][2]['utterance'], None)
except Stop: pass
