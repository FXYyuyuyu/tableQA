#!/usr/bin/env python3
"""Paired coverage sensitivity using existing extra labels; selection is frozen."""
import json
import pickle
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def main():
    report=json.loads((HERE/'report.json').read_text())
    extra=json.loads((ROOT/'src/experiments/e341_grain_audit/labels_extra_cosql.json').read_text())
    a=pickle.load(open(ROOT/'src/experiments/e340_error_targeted/anat_cosql_train.pkl','rb'))
    cases={ (str(c['did']),int(c['tid'])):c for c in map(json.loads,(HERE/'cases.jsonl').read_text().splitlines()) if c['dataset']=='cosql'}
    before=[];after=[]
    for i,t in enumerate(a['turns']):
        case=cases.get((str(t['did']),int(t['tid'])))
        if case and (case['before']!=t['win'] or bool(case['before_ok'])!=bool(a['WOK'][i])):raise RuntimeError('baseline differs')
        def extended(sql,ok):
            if not ok:return False
            if not (ROOT/'src/experiments/e341_grain_audit/suite_cosql_extra_v1'/t['db']).exists():return True
            v=extra['\x1f'.join((sql,t['gold'],t['db']))]
            if v['error']:raise RuntimeError('uncertain label')
            return v['ok']
        before.append(extended(t['win'],a['WOK'][i]))
        after.append(extended(case['after'],case['after_ok']) if case else before[-1])
    def score(fs):
        dialogs=defaultdict(list)
        for t,f in zip(a['turns'],fs):dialogs[t['did']].append(bool(f))
        d={k:all(v) for k,v in dialogs.items()}
        return 100*sum(fs)/len(fs),100*sum(d.values())/len(d),d
    bq,bi,bd=score(before);aq,ai,ad=score(after)
    report['datasets']['cosql']['extended_suite_sensitivity']=dict(baseline=dict(qm=bq,im=bi),aligned=dict(qm=aq,im=ai),
        delta_qm=aq-bq,delta_im=ai-bi,turn_wins=sum(y and not x for x,y in zip(before,after)),
        turn_losses=sum(x and not y for x,y in zip(before,after)),dialogue_wins=sum(ad[d] and not bd[d] for d in bd),
        dialogue_losses=sum(bd[d] and not ad[d] for d in bd))
    (HERE/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(report['datasets']['cosql']['extended_suite_sensitivity'])


if __name__=='__main__':main()
