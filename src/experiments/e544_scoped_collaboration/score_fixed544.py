"""Evaluate local donor deletion tests cut from identical native prefixes."""
from collections import Counter,defaultdict
import sys

DS=sys.argv[1]
sys.argv=sys.argv[:2]
from run544 import HERE,EXPS,DUAL,archive,read,write
from score543 import score

def run(ds):
    root=HERE/'fixed'/ds
    records=defaultdict(dict)
    for path in root.glob('*.json'):
        row=read(path)
        records[row['did']][row['arm']]=row
    expected={}
    for panel in ('natural','targeted'):
        for did,dialog in read(HERE/f'plan_{panel}_{ds}.json').items():
            tids=[i for i,s in enumerate(dialog['specs']) if s and s['p7_intent']]
            if tids:
                expected[did]=tids[0]
    assert records.keys()==expected.keys()
    assert all(set(r)==set((*DUAL,'native','public_matched')) and
               all(x['tid']==expected[d] for x in r.values()) for d,r in records.items())
    meta={(r['did'],r['tid']):r for r in read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
          if r['did'] in expected and r['tid']==expected[r['did']]}
    old=archive(ds,records)
    question_key=lambda turn,sql: ('train',ds,turn['db'],sql,meta[turn['did'],turn['tid']]['gold'])
    jobs=set()
    for did, arms in records.items():
        base=arms['native']
        jobs.update(question_key(t,t['sql']) for t in arms.values() if t['sql'])
        jobs.update(question_key(base,old[did][base['tid']][k]['pred_sql'])
                    for k in (0,5,6) if old[did][base['tid']][k]['pred_sql'])
    pool=HERE/'scores'/'fixed'
    (pool/'score_cache').mkdir(parents=True,exist_ok=True)
    score.HERE=pool
    grades=score.label(ds,jobs)
    summary=defaultdict(Counter)
    cases=[]
    for did,arms in records.items():
        for t in arms.values():
            t['ts']=grades.get(question_key(t,t['sql']),score.ZERO)['ts']
        standard=arms['native']
        pool=old[did][standard['tid']]
        donor_correct=[grades.get(question_key(standard,pool[k]['pred_sql']),score.ZERO)['ts'] for k in (0,6)]
        c=summary[standard['panel']]
        a=arms['aligned']['ts']
        wins={k:v['ts'] for k,v in arms.items()}
        c.update(sites=1,**{k+'_correct':int(v) for k,v in wins.items()})
        c.update(aligned_only=int(a and not any(wins[b] for b in ('p1','p7','public','public_matched'))),
                 aligned_beats_concat=int(a and not wins['concat']),
                 concat_beats_aligned=int(wins['concat'] and not a),
                 public_matched_prompt_drift=abs(arms['public_matched']['usage']['prompt_tokens']-
                                                arms['aligned']['usage']['prompt_tokens']))
        new=a and not any(donor_correct) and not wins['native']
        distinct=new and not any(wins[b] for b in ('p1','p7','public','public_matched'))
        c.update(new_cover=int(new),new_cover_joint_only=int(distinct))
        if new or len(set(wins.values()))>1:
            cases.append(dict(did=did,tid=standard['tid'],panel=standard['panel'],donor_correct=donor_correct,
                              wins=wins,new_cover=new,new_cover_joint_only=distinct))
    write(HERE/f'fixed_scores_{ds}.json',dict(counts=summary,cases=cases))
    print(ds,dict(summary),flush=True)

if __name__=='__main__':
    run(DS)
