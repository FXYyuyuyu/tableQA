"""Fixed-prefix consumer diagnostic, conditional on an observed production opportunity."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
import pickle
import sys

DS=sys.argv[2]
ARGS=sys.argv[:]
sys.argv=[sys.argv[0],DS]
from run545 import HERE,EXPS,Session,G,SLOTS,INSTRUCTION,read,write
from drafts545 import parsed,keys_for,key,outer_tables,operation_parts,relation_parts
from score543 import score

ARMS=('private','rel','ops','concat','linked','public','oracle')
RELFIELDS=('object','keys','from','where','change')
OPFIELDS=('object','select','group','having','order','limit','change')


def selectkeys(unit,keys):
    return {k:unit[k] for k in keys if k in unit}


def pad(session,text,template):
    length=lambda s: len(session.tok.encode(s,add_special_tokens=False))
    target=length(template)
    if length(text)>=target:
        return text
    prefix=text+'\n'
    for n in range(target-length(prefix)+4):
        output=prefix+' .' * n
        if length(output)==target:
            return output
    return text


def extract_oracle(ds,db,tree):
    """Oracle is built after the production assessment and only used in its own arm."""
    if tree is None:
        return None
    frm=tree.args.get('from_')
    if not frm or not frm.this or not hasattr(frm.this,'name') or tree.args.get('with_'):
        return None
    population=frm.this.name.lower()
    if population not in outer_tables(tree):
        return None
    where=tree.args.get('where')
    select=', '.join(key(s.unalias()) for s in tree.expressions)
    if tree.args.get('distinct'):
        select='DISTINCT '+select
    relation={'object':population,'keys':list(keys_for(ds,db,population)),
              'from':key(frm.this)+' '+ ' '.join(key(j) for j in tree.args.get('joins',[])),
              'where':key(where.this) if where else ''}
    operation={'object':population,'select':select}
    for name in ('group','having','order','limit'):
        node=tree.args.get(name)
        if not node:
            operation[name]=''
        elif name in ('group','order'):
            operation[name]=', '.join(key(i) for i in node.expressions)
        else:
            operation[name]=key(node.this if name=='having' else node.expression)
    return [relation,operation]


def plan(ds):
    scored=read(HERE/f'scored_rows_{ds}.json')
    survey=read(HERE/f'audit_input_{ds}.json')
    result=read(HERE/f'results_{ds}.json')
    pairs={(x['did'],x['tid']):x for x in result['cases'] if x['arm']=='hetero' and x['sources']=='r+o'}
    cohort='hetero'
    supplier=('r','o')
    composition='r+o'
    if not pairs:
        # A homogeneous comparator can still expose a real complementary
        # opportunity. Preserve its source identity and its own pool baseline.
        rows={(r['did'],r['tid']):r for r in scored}
        labels=pickle.loads((HERE/'score_cache'/f'labels_{ds}.pkl').read_bytes())
        for one,two in (('j1','j6'),('j6','j1')):
            candidate=one+'+'+two
            for (d,t),r in rows.items():
                if any(r['arms']['homo']['ok']):
                    continue
                entry=survey[d][t]
                s=entry['compositions']['homo'].get(candidate) or entry['object_only']['homo'].get(candidate)
                if s and labels.get(('train',ds,r['db'],s,r['gold']),score.ZERO)['ts']:
                    pairs[d,t]=True
            if pairs:
                cohort,supplier,composition='homo',(one,two),candidate
                break
    if not pairs:
        raise SystemExit('No reference-supported cross-draft opportunity in this dataset')
    rank=lambda row:hashlib.sha256(f"545/diagnostic/v1/{ds}/{row['did']}/{row['tid']}".encode()).digest()
    groups=defaultdict(list)
    for row in sorted(scored,key=rank):
        did,tid,db=row['did'],row['tid'],row['db']
        source=survey[did][tid]
        peers=source['compositions'][cohort]
        relaxed=source['object_only'][cohort]
        draft1,draft2=[source['units'][k] for k in supplier]
        if (did,tid) in pairs:
            bucket='complement'
        elif row['arms'][cohort]['label']['ts'] and composition in peers:
            bucket='already_correct'
        elif composition not in peers and draft1['parsed'] and draft2['parsed']:
            bucket='no_interface'
        else:
            continue
        if len(groups[bucket])>=(8 if bucket=='complement' else 4):
            continue
        ref=parsed(ds,db,row['gold'])
        oracle=extract_oracle(ds,db,ref)
        if not oracle:
            continue
        groups[bucket].append(dict(did=did,tid=tid,db=db,q=row['q'],bucket=bucket,
                          compatible=composition in peers or (bucket=='complement' and composition in relaxed),
                          key_verified=composition in peers,pool=cohort,source_slots=list(supplier),
                          original_all_wrong=not any(row['arms'][cohort]['ok']),
                          relation=selectkeys(draft1,RELFIELDS),operation=selectkeys(draft2,OPFIELDS)))
    combined=[r for rows in groups.values() for r in rows]
    if not groups['complement']:
        raise SystemExit('No supported reference form for the observed opportunity')
    path=HERE/f'consumer_plan_{ds}.json'
    write(path,combined)
    print(ds,{key:len(value) for key,value in groups.items()},flush=True)


def run(ds):
    from mtsql.state.dialogue import TurnCommit
    cases=read(HERE/f'consumer_plan_{ds}.json')
    # Only the oracle arm gets a reference-derived representation.
    refs={(r['did'],r['tid']):r['gold'] for r in read(HERE/f'scored_rows_{ds}.json')}
    data=read(HERE/f'plan_{ds}.json')
    session=Session(ds)
    out=HERE/'consumer'/ds
    out.mkdir(parents=True,exist_ok=True)
    def generate(case,arm):
        did,tid,db=case['did'],case['tid'],case['db']
        name=out/f'{did}-{tid}-{arm}.json'
        if name.exists():
            return
        qs=[t['q'] for t in data[did]]
        prior=read(HERE/'rollouts'/ds/f'{did}-j.json')[:tid]
        state=G.DialogueState(dialog_id=did,db_id=db,
                             commits=[TurnCommit(**node['commit']) for node in prior])
        left,right=case['relation'],case['operation']
        general=('Consider the following optional drafts. Check them against the user wording and '
                 'your own history. Keep your normal full solving and output format. ')
        concat=dict(relation=left,operation=right)
        link={'entity':left.get('object'),'rule':'Use the operation only over the compatible relation.'}
        if case['key_verified']:
            link['keys']=left.get('keys')
        else:
            link['key_status']='unverified, check the unit independently'
        linked=dict(concat,interface=link)
        payload=None
        if arm=='rel':
            payload={'relation':left}
        elif arm=='ops':
            payload={'operation':right}
        elif arm=='concat':
            payload=concat
        elif arm=='linked' and case['compatible']:
            payload=linked
        elif arm=='public':
            payload={'latest_user_words':qs[tid],
                     'previous_user_words':qs[tid-1] if tid else ''}
        elif arm=='oracle':
            a,b=extract_oracle(ds,db,parsed(ds,db,refs[(did,tid)]))
            payload=dict(relation=a,operation=b,interface={'entity':a['object'],'keys':a['keys'],
                           'rule':'Use the operation only over the verified relation and entity unit.'})
        message=INSTRUCTION['j']
        if payload is not None:
            extra=general+json.dumps(payload,ensure_ascii=False)
            if arm=='public':
                extra=pad(session,extra,general+json.dumps(linked,ensure_ascii=False))
            message+='\n'+extra
        row=session.call(did,db,qs,tid,6,state,message)
        write(name,dict(row,case=case,arm=arm))
    try:
        with ThreadPoolExecutor(int(os.getenv('WORKERS','16'))) as pool:
            jobs=[pool.submit(generate,c,a) for c in cases for a in ARMS]
            for future in as_completed(jobs):
                future.result()
    finally:
        session.close()


def grade(ds):
    cases=read(HERE/f'consumer_plan_{ds}.json')
    source={(r['did'],r['tid']):r for r in read(HERE/f'scored_rows_{ds}.json')}
    out=HERE/'consumer'/ds
    inputs={(c['did'],c['tid']):{a:read(out/f"{c['did']}-{c['tid']}-{a}.json") for a in ARMS} for c in cases}
    target=HERE/'consumer_scores'
    (target/'score_cache').mkdir(parents=True,exist_ok=True)
    score.HERE=target
    query=lambda c,s:('train',ds,c['db'],s,source[c['did'],c['tid']]['gold'])
    jobs={query(v['case'],v['sql']) for a in inputs.values() for v in a.values() if v['sql']}
    labels=score.label(ds,jobs)
    totals=defaultdict(Counter)
    rows=[]
    for id_,arms in inputs.items():
        case=arms['private']['case']
        r=source[id_]
        c=totals[case['bucket']]
        ok={}
        for a,v in arms.items():
            sql=v['sql']
            value=labels.get(query(case,sql),score.ZERO)['ts']
            ok[a]=value
            ref=parsed(ds,case['db'],r['gold'])
            ast=parsed(ds,case['db'],sql)
            reach=bool(ref is not None and ast is not None)
            c.update(**{f'{a}_correct':int(value),
                        f'{a}_rel':int(reach and relation_parts(ast)==relation_parts(ref)),
                        f'{a}_ops':int(reach and operation_parts(ast)==operation_parts(ref))})
        c.update(n=1,linked_unique=int(ok['linked'] and not any(ok[x] for x in ('private','rel','ops','public'))),
                 new_linked=int(ok['linked'] and not any(r['arms'][case.get('pool','hetero')]['ok'])),
                 linked_wins_vs_concat=int(ok['linked'] and not ok['concat']),
                 linked_loses_vs_concat=int(ok['concat'] and not ok['linked']))
        rows.append(dict(case=case,ts=ok,usage={a:v['usage'] for a,v in arms.items()}))
    write(HERE/f'consumer_results_{ds}.json',dict(totals=totals,rows=rows))
    print(ds,dict(totals),flush=True)

if __name__=='__main__':
    {'plan':plan,'run':run,'grade':grade}[ARGS[1]](DS)
