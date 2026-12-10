from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e444_paired_referent'))
import run_pair as pair
gen=pair.gen
from membership import PICK,matches,proposal,vocabulary


def decide(old,raw,prop,qs,port):
    context=dict(questions=qs,previous_prediction=old,rows_query=raw,members_query=prop['proposal'],field=prop['field'])
    msgs=[dict(role='system',content=PICK),dict(role='user',content=json.dumps(context,ensure_ascii=False))]
    key,p=gen.request('membership',msgs,160,port,HERE)
    try:
        value=json.loads(p['text']) if p['finish']=='stop' else None
    except ValueError:
        value=None
    quote=value.get('quote') if isinstance(value,dict) else None
    ok=isinstance(quote,str) and quote in qs[-1] and prop['phrase'].casefold() in quote.casefold() and value.get('reading')=='members'
    return dict(request=key,decision=value,accepted=bool(ok))


def mirror(ds,vocabs):
    all_cases=[]
    edits=[]
    records=[json.loads(l) for l in (EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open()]
    for g in records:
        old=['']*7
        qs=[]
        db=g['db']
        language=vocabs[db]
        database=gen.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
        for j,t in enumerate(g['turns']):
            cs=t['arms']['independent']['chains']
            q=cs[2]['question']
            qs.append(q)
            pointed=matches(q,language)
            for k,tr in enumerate(cs):
                raw=tr['pred_sql']
                candidate=proposal(old[k],raw,pointed,language,database)
                actual=raw
                if candidate:
                    case=dict(did=g['did'],tid=j,db=db,slot=k,question=q,old=old[k],before=raw,**candidate)
                    if k==2:
                        case.update(decide(old[k],raw,candidate,qs,8017+int(g['did'])%2))
                        if case['accepted']:
                            actual=candidate['proposal']
                            edits.append(dict(case,after=actual))
                    all_cases.append(case)
                old[k]=actual
    gen.write(HERE/f'cases_{ds}.json',all_cases)
    gen.write(HERE/f'candidates_{ds}.json',dict(changes=edits))
    print('mirror',ds,len(all_cases),len(edits),flush=True)


def fresh(ds,raw,vocabs):
    ids=gen.read(EXPS/gen.MIRRORS[ds])
    nonempty=[i for i,d in enumerate(raw) if d['interaction']]
    skip={nonempty[i] for i in ids}
    for loc,prefix in [(f,'panel') for f in ('e420_exclusion_transfer','e422_observed_exclusion/new_panel','e427_previous_result','e428_result_metadata','e436_display_history','e437_sort_contract')]+[
            ('e438_rowset_generation','panel_fresh'),('e440_list_memory/confirmation','panel_confirm'),('e441_typed_list/dialogue_confirmation','panel_confirm')]:
        skip.update(r['did'] for r in gen.read(EXPS/loc/f'{prefix}_{ds}.json'))
    for loc in ('e415_paired_scope','e444_paired_referent'):
        for p in gen.read(EXPS/loc/f'pairs_{ds}.json'):
            skip.update(i for i,j in p['ends'])
    if ds=='cosql':
        skip.update(r['did'] for r in gen.read(EXPS/'e438_rowset_generation/panel_motivation_cosql.json'))
    out=[]
    c=Counter()
    for i,d in sorted(enumerate(raw),key=lambda e:gen.digest(['e445',ds,e[0]])):
        db=d['database_id']
        qs=[t['utterance'] for t in d['interaction']]
        if i not in skip and db!='match_season' and c[db]<2 and any(matches(q,vocabs[db]) for q in qs[1:]):
            out.append(dict(did=i,db=db,qs=qs))
            c[db]+=1
            if len(out)==40:
                break
    gen.write(HERE/f'panel_{ds}.json',out)
    return out


def run(ds,d,cfg,prompter,tok,vocab):
    path=HERE/'dialogs'/f"{ds}-{d['did']}.json"
    if path.exists():
        return
    db=d['db']
    database=gen.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    port=8017+d['did']%2
    states={a:gen.DialogueState(str(d['did']),db) for a in ('plain','members')}
    out=[]
    for j,q in enumerate(d['qs']):
        choices={}
        for a,state in states.items():
            def request(kind,msgs,budget,port):
                body=dict(model='Qwen3-8B',messages=msgs,temperature=0,top_p=1,max_tokens=budget,chat_template_kwargs=dict(enable_thinking=False))
                key=gen.digest([kind,body])
                for folder in [*pair.prev.ORIGINALS,pair.prev.HERE/'requests',pair.HERE/'requests']:
                    f=folder/(key+'.json')
                    if f.exists():
                        packet=gen.read(f)
                        assert packet['body']==body
                        return key,packet
                return gen.request(kind,msgs,budget,port,HERE)
            client=gen.P3Client(tok,port,request)
            answer=gen.edit(cfg,client,prompter,state,db,q,None)
            sql=gen.snap_literals(gen.structured_postprocess(answer,str(database)),gen.build_value_map(str(database)))
            old=state.commits[-1].pred_sql if j else ''
            item=dict(raw=sql,prior=old,request=client.ids[0])
            if a=='members' and (p:=proposal(old,sql,matches(q,vocab),vocab,database)):
                item['option']=dict(p,**decide(old,sql,p,d['qs'][:j+1],port))
                if item['option']['accepted']:
                    sql=p['proposal']
            choices[a]=dict(item,sql=sql)
            state.commit(j,q,sql,sql)
        out.append(dict(did=d['did'],tid=j,db=db,q=q,arms=choices))
    gen.write(path,out)


def main():
    for f in ('dialogs','requests'):
        (HERE/f).mkdir(exist_ok=True)
    tok=gen.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    for ds in gen.RUNS:
        vocabs={m['db_id']:vocabulary(m) for m in gen.read(gen.ROOT/'data'/ds/'tables.json')}
        mirror(ds,vocabs)
        panel=fresh(ds,gen.read(gen.ROOT/'data'/ds/'train.json'),vocabs)
        cfg=gen.RunConfig.from_yaml(str(gen.ROOT/'src/runs'/gen.RUNS[ds]/'config.yaml'))
        prompter=gen.make_prompter(cfg)
        with ThreadPoolExecutor(16) as workers:
            list(workers.map(lambda d:run(ds,d,cfg,prompter,tok,vocabs[d['db']]),panel))
        print('fresh',ds,len(panel),flush=True)

if __name__=='__main__':
    main()
