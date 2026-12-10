"""Freeze an optional one-shot, rank-scoped sharing policy before inspecting grades."""
import json
import re
from pathlib import Path

import sqlglot
from sqlglot import exp

HERE = Path(__file__).resolve().parent
RANK = re.compile(r'\b(?:earliest|latest|first|last|(?:most|least) recent|most|least|highest|lowest|youngest|oldest|largest|smallest|fastest|slowest|longest|shortest|maximum|minimum|fewest|best|worst|top)\b',re.I)
REF = re.compile(r"\b(?:that|those|these|them|theirs?|its?|he|she|his|her|they|this)\b",re.I)

def form(sql):
    try:
        s = sqlglot.parse_one(sql,read='sqlite')
    except sqlglot.errors.SqlglotError:
        return None
    if not isinstance(s,exp.Select):
        return None
    limit=s.args.get('limit')
    if s.args.get('order') and limit and limit.expression and limit.expression.sql()=='1':
        return 'one'
    if any(s.find_all(exp.Min,exp.Max)):
        return 'extreme'
    return None

def main(ds):
    data = json.loads((HERE.parent/f'e383_baseline_interface/pool_{ds}_scoped_values.json').read_text())
    questions = {(r['did'],r['tid']):r['q'] for r in data}
    plan = json.loads((HERE/ds/'transfer_plan.json').read_text())
    events = {}
    for did,t in plan['selected'].items():
        i=t['first']
        q=questions[did,i]
        cue=bool(RANK.search(q) or REF.search(q) and RANK.search(questions[did,i-1]))
        forms=[form(s) for s in t['donors']]
        events[did]=dict(cue=cue,forms=forms,send=cue and set(forms)=={'one','extreme'})
    (HERE/ds/'rank_gate.json').write_text(json.dumps(events,indent=2))
    print(ds,sum(t['send'] for t in events.values()))

if __name__=='__main__':
    for ds in ('sparc','cosql'):
        main(ds)

def scan_mirror(ds):
    from sys import path
    path.insert(0,str(HERE.parent/'e476_evolutionary_chains'))
    from policy import execute
    events = {}
    with (HERE.parent/f'e392_history_factorial/dialogs_{ds}.jsonl').open() as f:
        for line in f:
            d=json.loads(line)
            prev=''
            for i,turn in enumerate(d['turns']):
                c=turn['arms']['independent']['chains']
                q=c[0]['question']
                cue=i and (RANK.search(q) or REF.search(q) and RANK.search(prev))
                prev=q
                if not cue:
                    continue
                s=[c[k]['pred_sql'] for k in (0,5)]
                if not all(s) or {form(v) for v in s}!={'one','extreme'}:
                    continue
                a,b=[execute(ds,d['db'],v) for v in s]
                if a[0]==b[0]=='ok' and a[1]!=b[1]:
                    events[d['did']]=dict(tid=i,db=d['db'],q=q)
                    break
    (HERE/ds/'rank_full_train.json').write_text(json.dumps(events,indent=2))
    print(ds,'full',len(events))
