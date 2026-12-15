"""Small producer follow-up: resolve physical entity keys from schema metadata."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import sys

MODE,DS=sys.argv[1:3]
sys.argv=sys.argv[:1]+[DS]
from run545 import HERE,Session,G,read,write
from drafts545 import draft,interface,keys_for,rel_tree,declared_object,outer_tables
from mtsql.state.dialogue import TurnCommit

HINT=('Keep your native complete solving and output format. Before the final SQL line emit '
      'one short REL line as JSON: {"object":"entity table","from":"base table and joins or empty",'
      '"where":"full row condition without WHERE, or empty","change":"KEEP/ADD/REPLACE/REMOVE/RESET/?"}. '
      'Focus on which rows the user means. Keep the AND/OR and negation scope. Preserve applicable '
      'earlier restrictions unless the latest request removes them. The database supplies physical '
      'identity keys. Do not put projected attributes or aggregation in this relation sketch. '
      'Then finish the full SQL, including output and operations.')


def ground(ds,db,unit):
    obj=declared_object(unit)
    rel=rel_tree(ds,db,unit)
    if rel is None or not obj or obj not in outer_tables(rel):
        return unit
    physical=keys_for(ds,db,obj)
    if not physical:
        return unit
    return dict(unit,keys=list(physical),declared_keys=unit.get('keys',[]),
                key_provenance='database_schema',changes_sql=False)


def generate(ds):
    audit=read(HERE/f'audit_input_{ds}.json')
    panel=read(HERE/f'plan_{ds}.json')
    pool=[r for seq in audit.values() for r in seq if
          r['units']['o']['parsed'] and r['units']['r']['parsed']]
    rank=lambda x:hashlib.sha256(f"545/key-derivation/v1/{ds}/{x['did']}/{x['tid']}".encode()).digest()
    sites=[]
    seen=set()
    for x in sorted(pool,key=rank):
        if x['did'] not in seen:
            sites.append(x)
            seen.add(x['did'])
        if len(sites)==12:
            break
    dest=HERE/'producer_refinement'/ds
    dest.mkdir(parents=True,exist_ok=True)
    write(HERE/f'producer_plan_{ds}.json',[(x['did'],x['tid']) for x in sites])
    session=Session(ds)
    def submit(x):
        did,tid,db=(x[k] for k in ('did','tid','db'))
        path=dest/f'{did}-{tid}.json'
        if path.exists():
            return
        qs=[r['q'] for r in panel[did]]
        private=read(HERE/'rollouts'/ds/f'{did}-r.json')[:tid]
        state=G.DialogueState(dialog_id=did,db_id=db,
                             commits=[TurnCommit(**a['commit']) for a in private])
        answer=session.call(did,db,qs,tid,0,state,HINT)
        raw=read(HERE/'requests'/ds/f"{answer['request']}.json")['text']
        r0,r1=x['units']['r'],draft(raw,'rel','r',tid)
        operation=x['units']['o']
        variants={'strict_old':r0,'schema_old':ground(ds,db,r0),'schema_new':ground(ds,db,r1)}
        joins={a:interface(ds,db,u,operation) for a,u in variants.items()}
        write(path,dict(did=did,tid=tid,db=db,new=answer,variants=variants,joins=joins))
    try:
        with ThreadPoolExecutor(12) as pool:
            jobs=[pool.submit(submit,x) for x in sites]
            for job in as_completed(jobs):
                job.result()
    finally:
        session.close()


def grade(ds):
    from drafts545 import relation_parts,parsed
    from score543 import score
    source={(r['did'],r['tid']):r for r in read(HERE/f'scored_rows_{ds}.json')}
    plan=read(HERE/f'producer_plan_{ds}.json')
    folder=HERE/'producer_refinement'/ds
    result=[read(folder/f'{d}-{t}.json') for d,t in plan]
    audit=read(HERE/f'audit_input_{ds}.json')
    query=lambda x,s:('train',ds,x['db'],s,source[x['did'],x['tid']]['gold'])
    jobs={query(x,s) for x in result for s in [*x['joins'].values(),x['new']['sql'],
          audit[x['did']][x['tid']]['sqls']['r']] if s}
    score.HERE=HERE/'refinement_scores'
    (score.HERE/'score_cache').mkdir(parents=True,exist_ok=True)
    labels=score.label(ds,jobs)
    totals=Counter()
    for x in result:
        ref=parsed(ds,x['db'],source[x['did'],x['tid']]['gold'])
        x['correct']={}
        for arm,u in x['variants'].items():
            tree=rel_tree(ds,x['db'],u)
            rel_ok=bool(ref is not None and tree is not None and relation_parts(ref)==relation_parts(tree))
            sql=x['joins'][arm]
            joined=bool(sql and labels[query(x,sql)]['ts'])
            totals.update(**{arm+'_relation':int(rel_ok),arm+'_compatible':int(bool(sql)),
                             arm+'_correct_composite':int(joined)})
            x['correct'][arm]=dict(relation=rel_ok,joined=joined)
        new=x['new']['sql']
        old=audit[x['did']][x['tid']]['sqls']['r']
        totals.update(plain_r_sql_correct=int(bool(old and labels[query(x,old)]['ts'])),
                      schema_r_sql_correct=int(bool(new and labels[query(x,new)]['ts'])))
    write(HERE/f'producer_refinement_{ds}.json',dict(sites=len(result),totals=totals,rows=result))
    print(ds,len(result),totals,flush=True)

if __name__=='__main__':
    {'run':generate,'grade':grade}[MODE](DS)
