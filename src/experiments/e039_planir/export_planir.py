#!/usr/bin/env python3
"""Export B_planir SFT data: target = PlanIR(gold)+SQL; gold history each turn rendered as PlanIR.
Controlled A/B vs B0 (light plan, gold-H 76.31): same 9025 train turns, same config, ONLY the
target/history granularity differs (rich schema-grounded PlanIR vs B0's coarse plan). Decides
whether explicit schema-grounding supervision raises the turn-level ceiling or hurts (MTSQL-R1
cautionary: their structured-SFT 75.1 < SQL-only 78.3)."""
import json, os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e039_planir')
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.data.loader import load_dialogues
from render_planir import render

OUT = 'src/experiments/e039_planir/data'; os.makedirs(OUT, exist_ok=True)
cfg = RunConfig.from_yaml('src/configs/e017_think_qwen.yaml'); cfg.run_name='e039_export'
os.makedirs(cfg.run_dir, exist_ok=True)
prompter = make_prompter(cfg)
train = load_dialogues('sparc','train')
n=skip=0
with open(f'{OUT}/planir_b.jsonl','w',encoding='utf-8') as f:
    for i,dlg in enumerate(train):
        db=dlg['database_id']; inter=dlg['interaction']; hist=[]
        for j,turn in enumerate(inter):
            prev_gold = inter[j-1]['query'] if j>0 else None
            tgt = render(turn['query'], prev_gold)
            if tgt is None: skip+=1; hist.append({'utterance':turn['utterance'],'query':'SQL: '+turn['query']}); continue
            built = prompter.build(db, hist+[{'utterance':turn['utterance']}])
            msgs = built+[{'role':'assistant','content':tgt}]
            f.write(json.dumps({'messages':msgs,'db_id':db,'dialog_id':i,'turn_id':j},ensure_ascii=False)+'\n')
            n+=1
            hist.append({'utterance':turn['utterance'],'query':tgt})  # gold PlanIR history (teacher forcing)
print(f'wrote {n} PlanIR SFT examples ({skip} unparse-skipped) -> {OUT}/planir_b.jsonl')
