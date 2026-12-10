#!/usr/bin/env python3
"""e190 J7:A7 链第一个"锚定且自身反馈开火"的追问轮,截获提示,有/无反馈逐字比较。"""
import difflib, json, os, sys
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.llm.client import LLMClient
from mtsql.data.loader import load_dialogues
from mtsql.state.dialogue import DialogueState
from mtsql.state import sql_state as S
from mtsql.gen import paradigms as P
from mtsql.pipeline.exec_feedback import fb_note
cfg = RunConfig.from_yaml('src/experiments/e190_a7_feedback/e190_train_A7fb.yaml')
pr = make_prompter(cfg)
D = load_dialogues('sparc', 'train'); ids = json.load(open(cfg.dialog_ids)); D = [D[i] for i in ids]
orig = {}
for l in open('src/runs/e179_opfirst_a7/traces.jsonl', encoding='utf-8'):
    t = json.loads(l); orig[(t['dialog_id'], t['turn_id'])] = t
class Stop(Exception): pass
got = []
class L:
    def chat(self, m, **k): got.append(m); raise Stop()
for i, d in enumerate(D):
    st = DialogueState(dialog_id=str(i), db_id=d['database_id'])
    for j, turn in enumerate(d['interaction']):
        if j > 0:
            fb = fb_note(st.commits[-1].pred_sql, d['database_id'], 'sparc')
            if fb and P._opf_gate_anchor(cfg, st, d['database_id'])[0]:
                out = []
                for note in ('', fb):
                    st._fb_note = note; got.clear()
                    try: P.opfirst(cfg, L(), pr, st, d['database_id'], turn['utterance'], None)
                    except Stop: pass
                    out.append('\n'.join(m['content'] for m in got[0]).splitlines())
                for l in difflib.unified_diff(out[0], out[1], lineterm='', n=1): print(l[:250])
                sys.exit(0)
        t = orig[(str(i), j)]
        st.commit(j, t['question'], t['pred_sql'], t['response'], S.extract(t['pred_sql']))
