"""Check how many known historical flips are addressed by the frozen witness rules."""
from collections import Counter
import json
import pickle

from checks import HERE, EXPS, contrasts, text_proof, history_proof
from plan541 import read, source_of, same_claim

HISTORY=EXPS/'e392_history_factorial'
AUDIT=EXPS/'e540_history_branch'

def audit(ds,cache):
    selected=read(AUDIT/f'audit_{ds}.json')['flips']
    targets={r['did']:r for r in selected}
    meta={(r['did'],r['tid']):r for r in read(EXPS/f'e383_baseline_interface/pool_{ds}_scoped_values.json')}
    counts=Counter()
    events=[]
    with (HISTORY/f'dialogs_{ds}.jsonl').open() as f:
        for d in map(json.loads,f):
            did,db=d['did'],d['db']
            if did not in targets:
                continue
            target=targets[did]
            tid=target['first_ts_delta']
            history=[]
            for index,tr in enumerate(d['turns'][:tid+1]):
                r=meta[did,index]
                sqls=[cache[ds,t['pred_sql'],r['gold'],db]['value']['sql']
                      for t in tr['arms']['independent']['chains']]
                history.append(dict(tid=index,q=r['q'],slots=sqls,db=db))
            cur=history.pop()
            event=next(e for e in target['events'] if e['tid']==tid)
            submitted=event['choice'][0]['sql']
            recipient,_=source_of(ds,db,submitted,cur['slots'])
            findings=[]
            known=set()
            peers=[]
            for k,issue in enumerate(contrasts(ds,db,cur['slots'])):
                notes=[]
                text=text_proof(issue,cur['q'],history,tid)
                if text:
                    notes.append(dict(text,source='text',question_id=k))
                if history:
                    for s in range(len(cur['slots'])):
                        own=history_proof(ds,db,issue,cur,history,s,cur['slots'])
                        if own:
                            notes.append(dict(own,question_id=k))
                for note in notes:
                    if note['source'] in ('text',recipient):
                        known.add(same_claim(note))
                if recipient is not None:
                    for note in notes:
                        if note['source'] not in ('text',recipient) and same_claim(note) not in known:
                            peers.append(note)
                            known.add(same_claim(note))
                findings.append(dict(issue=issue,notes=notes))
            arm='win' if target['win'] else 'loss'
            counts[f'{arm}_dialogues']+=1
            counts[f'{arm}_findings']+=bool(findings)
            counts[f'{arm}_novel_peer']+=bool(peers)
            # The legacy case list is outcome-selected. Labels enter here only
            # to interpret the already constructed evidence.
            labels=[v['ts'] for v in event['independent']]
            counts[f'{arm}_peer_right_direction']+=any(labels[n['pass_slot']] and not labels[n['fail_slot']] for n in peers)
            counts[f'{arm}_text_or_own_right_direction']+=any(
                labels[n['pass_slot']] and not labels[n['fail_slot']] for c in findings for n in c['notes']
                if n['source'] in ('text',recipient))
            events.append(dict(did=did,tid=tid,win=target['win'],recipient=recipient,
                               contrasts=findings,novel=peers))
    assert counts['win_dialogues']+counts['loss_dialogues']==len(targets)
    return dict(counts=counts,events=events)

if __name__=='__main__':
    cache=pickle.loads((HISTORY/'candidate_cache.pkl').read_bytes())
    for ds in ('sparc','cosql'):
        result=audit(ds,cache)
        (HERE/f'e395_witness_{ds}.json').write_text(json.dumps(result,ensure_ascii=False,indent=1))
        print(ds,result['counts'],flush=True)
