import json
import sys
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e477_seven_call_evidence'))
from e477_common import DATASETS,wave_gate,write
from reference_gate import contested_reference

for ds in DATASETS:
    selected={}
    denominator=Counter()
    with (EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open() as f:
        for d in map(json.loads,f):
            previous=[]
            denominator['dialogues']+=1
            for j,t in enumerate(d['turns']):
                cs=t['arms']['independent']['chains']
                current=[x['pred_sql'] for x in cs]
                q=cs[0]['question']
                denominator['turns']+=1
                if j and contested_reference(ds,d['db'],q,previous):
                    name,groups=wave_gate(ds,d['db'],current)
                else:
                    name,groups=None,[]
                if name=='weak' and len(groups)>=2:
                    if d['did'] not in selected:
                        selected[d['did']]=j
                        denominator['regenerated_slots_per_arm']+=2*(len(d['turns'])-j)
                    denominator['qualified_transitions']+=1
                previous=current
    print(ds,len(selected),denominator,flush=True)
    write(HERE/f'ref_surface_{ds}.json',dict(first=selected,counts=denominator))
