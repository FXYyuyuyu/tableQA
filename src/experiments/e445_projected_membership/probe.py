import json
from run_membership import HERE,EXPS,gen
from membership import query

def ask(row,qs):
    tree,_=query(row['old'])
    prior_filter=tree.args['where'].sql(dialect='sqlite')
    situation=dict(past_questions=qs[:-1],current=qs[-1],previous_displayed_field=row['field'],previous_source_filter=prior_filter)
    votes=[]
    for order in ('include|exclude|unclear','exclude|include|unclear'):
        system=("Suppose another database row has one of the values that appeared in the previous displayed field, "
                "but does not satisfy the previous source filter. It meets any other new requirement in the current question. "
                "According to the CURRENT user's intended population, should this other row contribute to the answer? "
                "Include means the current question ranges over rows with any previously displayed value. Exclude means "
                "the user still restricts to the original source rows. Use unclear if the wording leaves it open. "
                'Reply only as JSON {"other_row":"'+order+'","quote":"contiguous words of the CURRENT question"}.')
        msgs=[dict(role='system',content=system),dict(role='user',content=json.dumps(situation,ensure_ascii=False))]
        key,p=gen.request('value_probe',msgs,160,8017+int(row['did'])%2,HERE)
        try:
            o=json.loads(p['text']) if p['finish']=='stop' else None
        except ValueError:
            o=None
        quote=o.get('quote') if isinstance(o,dict) else None
        ok=isinstance(quote,str) and quote in qs[-1] and row['phrase'].casefold() in quote.casefold() and o.get('other_row')=='include'
        votes.append(dict(request=key,response=o,accepted=bool(ok)))
    return votes

def main():
    jobs=[]
    for ds in gen.RUNS:
        mirror={d['did']:[t['arms']['independent']['chains'][2]['question'] for t in d['turns']] for d in map(json.loads,(EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open())}
        for row in gen.read(HERE/f'cases_{ds}.json'):
            jobs.append((ds,'mirror',row,mirror[row['did']][:row['tid']+1]))
        for row in gen.read(HERE/f'trace_options_{ds}.json'):
            d=gen.read(EXPS/'e442_evidence_delta/dialogs'/f"mirror-{ds}-{row['did']}.json")
            arm=d[row['tid']]['arms']['shared']
            jobs.append((ds,'trace',dict(row,slot=2,old=arm['prev'],before=arm['sql']),mirror[row['did']][:row['tid']+1]))
        for d in gen.read(HERE/f'panel_{ds}.json'):
            for r in gen.read(HERE/'dialogs'/f"{ds}-{d['did']}.json"):
                a=r['arms']['members']
                if 'option' in a:
                    jobs.append((ds,'fresh',dict(a['option'],did=d['did'],db=d['db'],tid=r['tid'],slot=2,old=a['prior'],before=a['raw']),d['qs'][:r['tid']+1]))
    results=[]
    for ds,split,r,qs in jobs:
        votes=ask(r,qs)
        results.append(dict(ds=ds,split=split,case=r,votes=votes,accepted=all(v['accepted'] for v in votes)))
    gen.write(HERE/'probe_cases.json',results)
if __name__=='__main__':
    main()
