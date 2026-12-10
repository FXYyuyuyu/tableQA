from collections import defaultdict,Counter
from pathlib import Path
import json
import sys
OUT=Path(__file__).resolve().parent
SRC=OUT.parent/'e396_dev_history'
sys.path.insert(0,str(SRC))
from audit_chapter import read,paired

def run(ds):
    rows=read(SRC/'first_reallocation'/f'paired_{ds}.json')
    groups=defaultdict(list)
    for r in rows:groups[r['did']].append(r)
    d=Counter();cases=[]
    for did,seq in groups.items():
        a=[r['arms']['typed_select'] for r in seq];b=[r['arms']['first_reallocation'] for r in seq]
        assert all(x['slots']==y['slots'] for x,y in zip(a[1:],b[1:]))
        base=[r['final']['ts'] for r in a];alt=[r['final']['ts'] for r in b]
        d['first_turns']+=1
        for k in (2,6):
            d[f'old_slot{k}_correct']+=a[0]['slots'][k];d[f'new_slot{k}_correct']+=b[0]['slots'][k]
        d['base_first_correct']+=base[0];d['new_first_correct']+=alt[0]
        d['base_first_covered']+=bool(a[0]['support']);d['new_first_covered']+=bool(b[0]['support'])
        d['failed_dialogues']+=not all(base)
        d['exactly_one_error']+=base.count(False)==1
        d['only_first_wrong']+=not base[0] and all(base[1:])
        d['only_first_wrong_covered']+=not base[0] and all(base[1:]) and bool(a[0]['support'])
        d['first_wins']+=alt[0] and not base[0];d['first_losses']+=base[0] and not alt[0]
        d['followup_flips']+=sum(x!=y for x,y in zip(base[1:],alt[1:]))
        if base!=alt:cases.append(dict(did=did,before=base,after=alt))
    return dict(stats=d,paired=paired(rows,'first_reallocation','typed_select'),cases=cases,
                metrics=read(SRC/'first_reallocation/report.json')['datasets'][ds]['first_reallocation']['metrics'])
if __name__=='__main__':
    result={ds:run(ds) for ds in ('sparc','cosql')}
    (OUT/'first_report.json').write_text(json.dumps(result,indent=2))
    for ds,data in result.items():print(ds,data['stats'],data['metrics'])
