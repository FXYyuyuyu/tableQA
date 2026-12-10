from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
import numpy as np

OUT=Path(__file__).resolve().parent
EXPS=OUT.parent
sys.path.insert(0,str(EXPS/'e404_blind_followup'))
from evaluate import compare,truth


def load(path):
    return json.loads(path.read_text())


def groups(rows):
    result=defaultdict(list)
    for r in rows:
        assert len(result[r['did']])==r['tid']
        result[r['did']].append(r)
    return list(result.values())


def diagnose(dialogs,arm):
    count=Counter()
    for g in dialogs:
        a=[r['arms'][arm] for r in g]
        slots=np.array([t['slots'] for t in a],bool)
        same=bool(slots.all(axis=0).any())
        per_turn=bool(slots.any(axis=1).all())
        submitted=all(t['final']['ts'] for t in a)
        count.update(dialogues=1,same_chain=same,per_turn=per_turn,must_switch=per_turn and not same,
                     submitted=submitted,submitted_on_must_switch=submitted and per_turn and not same,
                     submitted_outside_pool=submitted and not per_turn)
    return dict(count)


def contrasts(dialogs):
    def flags(arm):
        return np.array([truth([r['arms'][arm]['final'] for r in g]) for g in dialogs])
    base=flags('typed_select')
    dbs=np.array([g[0]['db'] for g in dialogs])
    result={}
    for i in range(7):
        arm=f'without_p{i+1}'
        val=flags(arm)
        changes=val[:,5]-base[:,5]
        output=compare(val,base,dbs)
        unique=0
        for g in dialogs:
            for r in g:
                a=r['arms']['typed_select']['slots']
                b=r['arms'][arm]['slots']
                assert len(a)==7 and b==a[:i]+a[i+1:]
                unique+=int(any(a) and not any(b))
        result[arm]=dict(output,unique_turns=unique,dialogue_wins=int((changes==1).sum()),
                         dialogue_losses=int((changes==-1).sum()))
    return result


if __name__=='__main__':
    report={}
    for ds in ('sparc','cosql'):
        samples=groups(load(EXPS/'e396_dev_history/sampling'/f'paired_{ds}.json'))
        report[ds]={arm:diagnose(samples,arm) for arm in ('reference7','sc7')}
        print(ds,report[ds])
        if (OUT/'evaluation'/f'paired_{ds}.json').exists():
            runs=groups(load(OUT/'evaluation'/f'paired_{ds}.json'))
            report[ds]['leave_one_out']=contrasts(runs)
    (OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
