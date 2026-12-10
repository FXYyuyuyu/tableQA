"""Peer-corroborated operator checks and sequential public-history replay."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(HERE.parent.glob('e496_*'))))
from editvote import parts, paired, read, signature, sources

def cues(question):
    q = question.lower()
    required = set()
    for pattern, feature in [
        (r'\b(?:descending|decreasing)\b|highest to lowest', 'desc'),
        (r'\b(?:ascending|increasing)\b|lowest to highest', 'asc'),
        (r'\b(?:average|mean)\b', 'avg'),
        (r'\b(?:how many|number of)\b', 'count'),
        (r'\b(?:sum of)\b', 'sum'),
    ]:
        if re.search(pattern, q):
            required.add(feature)
    if required & {'avg','sum','count'} and re.search(r'\b(?:each|per|for every)\b', q):
        required.add('group')
    limit = re.search(r'\b(?:top|bottom|first|last) (\d+)\b', q)
    if limit:
        required.add('limit '+str(int(limit[1])))
    return required

def features(p):
    projection, _, group, ordering, limit, _, _ = p
    out = set(re.findall(r'\b(count|avg|sum)\s*\(', ' '.join(projection).lower()))
    if group:
        out.add('group')
    if ordering:
        out.add('desc' if re.search(r'\bdesc\b', ordering[0], re.I) else 'asc')
    out.update(x.lower() for x in limit)
    return out

def choose(ds, db, q, incumbent, sqls, anchor, predicates_only=False, past_questions=None):
    required = set() if predicates_only else cues(q)
    history = anchor and re.search(r'\b(?:of those|of these|among them|among those|among these|their|these|those)\b',q,re.I)
    if not required and not history:
        return
    base = parts(ds,db,incumbent)
    if not base:
        return
    previous = parts(ds,db,anchor) if history else None
    # Only carry literal top-level predicates common to the public anchor and two current slots.
    filters = set(x for x in previous[1] if re.search(r"'[^']+'|\b\d+\b",x)) if previous else set()
    if past_questions is not None:
        spoken = set(re.findall(r"\b\d+\b", past_questions))
        filters = {f for f in filters if set(re.findall(r"\b\d+\b", f)) <= spoken}
    panel = [parts(ds,db,s) if s else None for s in sqls]
    filters = {f for f in filters if sum(bool(p and f in p[1]) for p in panel)>=2}
    def fits(p):
        return required <= features(p) and filters <= set(p[1])
    if fits(base):
        return
    votes = {}
    for k,p in enumerate(panel):
        if p and fits(p):
            sig = signature(ds,db,sqls[k])
            if sig is not None:
                votes.setdefault(sig,[]).append(k)
    if len(votes)==1:
        slots=next(iter(votes.values()))
        if len(slots)>=2:
            return slots[0]

def run(ds,split):
    _,base,pool,meta=sources(ds,split)
    grades=read(next(HERE.parent.glob('e492*/dev/paired_'+ds+'.json'))) if split=='dev' else pool
    seeds={e['i']:e['picks']['current_unstratified'] for e in read(next(HERE.parent.glob('e496*/edit_'+split+'_'+ds+'.json')))['events'] if 'current_unstratified' in e['picks']}
    arms=['seed','operators','frozen','rolling','carry_fixed','carry_rolling','carry_alone','grounded']
    rows=[]; changes=[]; touched=Counter()
    assert len(base)==len(pool)==len(meta)==len(grades)
    for i,(r,p,m,g) in enumerate(zip(base,pool,meta,grades)):
        assert all((str(x['did']),x['tid'])==(str(r['did']),r['tid']) for x in (p,m,g))
        flags=g['arms']['typed_select']['slots'] if split=='dev' else g['flags']
        sqls=p['sqls']; seed=seeds.get(i); inc=r['sql'] if seed is None else sqls[seed]
        fixed=base[i-1]['sql'] if r['tid'] else None
        if not r['tid']:
            prior=carry_prior=alone_prior=grounded_prior=None
            past_questions=[]
        picks={'seed':seed}
        q=m['q']
        for arm,anchor in [('operators',None),('frozen',fixed),('rolling',prior)]:
            k=choose(ds,r['db'],q,inc,sqls,anchor)
            picks[arm]=seed if k is None else k
        for arm,anchor in [('carry_fixed',fixed),('carry_rolling',carry_prior),('carry_alone',alone_prior)]:
            start = r['sql'] if arm=='carry_alone' else inc
            k=choose(ds,r['db'],q,start,sqls,anchor,predicates_only=True)
            picks[arm]=(None if arm=='carry_alone' else seed) if k is None else k
        k=choose(ds,r['db'],q,inc,sqls,grounded_prior,predicates_only=True,past_questions=' '.join(past_questions))
        picks['grounded']=seed if k is None else k
        def selected(k):return r['sql'] if k is None else sqls[k]
        vals={a:r['after']['ts'] if k is None else flags[k] for a,k in picks.items()}
        if r['tid'] and fixed!=prior:
            touched['changed_prior_sql']+=1
            if selected(picks['frozen'])!=selected(picks['rolling']):
                touched['changed_next_sql']+=1
        if any(k is not None for k in picks.values()):
            changes.append(dict(i=i,did=r['did'],tid=r['tid'],db=r['db'],q=q,picks=picks,base=r['after']['ts'],labels=vals))
        rows.append(dict(did=r['did'],base=r['after']['ts'],**vals))
        if r['tid'] and fixed!=carry_prior:
            touched['carry_changed_prior']+=1
            if selected(picks['carry_fixed'])!=selected(picks['carry_rolling']):
                touched['carry_changed_next']+=1
        carry_prior=selected(picks['carry_rolling'])
        alone_prior=selected(picks['carry_alone'])
        grounded_prior=selected(picks['grounded'])
        past_questions.append(q)
        prior=selected(picks['rolling'])
    scores={a:paired(rows,'base',a) for a in arms}
    for b,a in [('seed','operators'),('operators','frozen'),('frozen','rolling'),('seed','carry_rolling'),('carry_fixed','carry_rolling'),('seed','grounded')]:
        scores[a+' minus '+b]=paired(rows,b,a)
    result=dict(n=len(rows),scores=scores,history=touched,changes=changes)
    (HERE/f'{split}_{ds}.json').write_text(json.dumps(result,indent=2))
    print(ds,split,scores,touched)
if __name__=='__main__':
    run(*sys.argv[1:])
