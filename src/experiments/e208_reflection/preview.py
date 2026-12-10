#!/usr/bin/env python3
"""J7:经验链(e170 + 经验库)在 train 一个追问轮发出的提示,与 e170 原提示逐字比较(不调用模型)。"""
import difflib, json, os, sys
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.data.loader import load_dialogues
from mtsql.state.dialogue import DialogueState
from mtsql.state import sql_state as S
from mtsql.planning import transition as TR
a = RunConfig.from_yaml('src/runs/e170_shapefirst_vhfollow/config.yaml'); b = RunConfig.from_yaml('src/experiments/e208_reflection/e208_train.yaml')
D = load_dialogues('sparc', 'train'); ids = json.load(open(a.dialog_ids)); D = [D[i] for i in ids]
orig = {}
for l in open('src/runs/e170_shapefirst_vhfollow/traces.jsonl', encoding='utf-8'):
    t = json.loads(l); orig[(t['dialog_id'], t['turn_id'])] = t
i = 3; d = D[i]; TR._TLS.exclude_db = d['database_id']
st = DialogueState(dialog_id=str(i), db_id=d['database_id'])
for j in range(2):
    t = orig[(str(i), j)]; st.commit(j, t['question'], t['pred_sql'], t['response'], S.extract(t['pred_sql']))
msgs = []
for cfg in (a, b):
    pr = make_prompter(cfg); inter = st.interaction(current_utterance=d['interaction'][2]['utterance'])
    msgs.append('\n'.join(m['content'] for m in pr.build(d['database_id'], inter)).splitlines())
for l in difflib.unified_diff(msgs[0], msgs[1], lineterm='', n=0): print(l[:240])
