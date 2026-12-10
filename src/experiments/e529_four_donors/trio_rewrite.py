"""Retain all three independent generations; test a literal omission in P7's own rewrite."""
from collections import Counter
from pathlib import Path
import json
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e477_seven_call_evidence'))
from e477_components import bound, predicates, execute, exp

REWRITE=re.compile(r'^\s*SELF[- ]CONTAINED\s*:\s*(.+)$',re.I|re.M)
REF=re.compile(r"\b(it|its|they|their|them|he|his|she|her|that|those|these|same)\b",re.I)
NEG=re.compile(r"\b(not|except|excluding|exclude|without|instead|other than|different|either|or)\b",re.I)

def contains(text,value):
    return re.search(r'(?<!\w)'+re.escape(value)+r'(?!\w)',text,re.I) is not None

def receiver(ds,r,prev,text):
    q=r['q']
    if NEG.search(q) or NEG.search(text):return
    base=r['arms']['P167']
    options=[]
    for j,sql in enumerate(base['slots'][:2]):
        node=bound(ds,r['db'],sql)
        if node is None:continue
        for part in predicates(node):
            if not (isinstance(part,exp.EQ) and isinstance(part.left,exp.Column) and isinstance(part.right,exp.Literal) and part.right.is_string):
                continue
            v=part.right.this
            if len(v.strip())<2 or not contains(text,v):continue
            if not (contains(q,v) or REF.search(q) and contains(prev,v)):continue
            if any(v.casefold() in s.casefold() for s in (base['chosen'],base['slots'][2])):continue
            status,sig,_=execute(ds,r['db'],sql)
            if status=='ok':
                options.append((j,v,sig))
    if options and len({x[2] for x in options})==1:
        return min(options,key=lambda x:x[0])[:2]

def main(ds):
    rows=json.loads((HERE.parent/f'e523_compact_roster/rows_full_{ds}.json').read_text())
    lookup={(r['did'],r['tid']):r for r in rows}
    counts=Counter(); flips=[]; events=[]
    for line in (HERE.parent/f'e392_history_factorial/dialogs_{ds}.jsonl').open():
        d=json.loads(line); before=[]; after=[];prev=''
        for tid,turn in enumerate(d['turns']):
            r=lookup[d['did'],tid];a=r['arms']['P167'];ok=a['label']['ts']
            before.append(ok)
            reply=turn['arms']['independent']['chains'][6]['response'].split('</think>')[-1]
            m=REWRITE.search(reply)
            choice=receiver(ds,r,prev,m[1]) if tid and m else None
            if choice is not None:
                j,v=choice
                other=a['ok'][j]
                events.append(dict(did=d['did'],tid=tid,slot=(1,6)[j],literal=v))
                if ok!=other:flips.append(dict(events[-1],win=other))
                ok=other
            after.append(ok);prev=r['q']
        counts['im_win']+=all(after) and not all(before);counts['im_loss']+=all(before) and not all(after)
    counts['changed']=len(events); counts['qm_win']=sum(x['win'] for x in flips);counts['qm_loss']=len(flips)-counts['qm_win']
    (HERE/ds/'trio_rewrite.json').write_text(json.dumps(dict(counts=counts,events=events,flips=flips),indent=2))
    print(ds,counts,flush=True)
if __name__=='__main__':
    for ds in ('sparc','cosql'):main(ds)
