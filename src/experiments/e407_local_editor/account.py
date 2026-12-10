import statistics
from collections import Counter,defaultdict
from common import *


def archive_usage(panel):
    # Original successful model requests carry dialogue, arm and slot in the transport key.
    by_key=defaultdict(list)
    with (ARCH/'stream_requests.jsonl').open() as f:
        for r in map(json.loads,f):
            parts=r['key'].split(':')
            if r.get('state')=='complete' and len(parts)==5 and parts[3]=='independent' and r.get('usage'):
                ds,did,j,_,k=parts
                by_key[ds,did,int(j),int(k)].append(r)
    archived=defaultdict(lambda:defaultdict(list))
    test={(d['ds'],d['did']) for d in panel if d['split']=='test'}
    for ds in SETS:
        with (ARCH/f'dialogs_{ds}.jsonl').open() as f:
            for d in map(json.loads,f):
                if (ds,d['did']) not in test:
                    continue
                for j,t in enumerate(d['turns']):
                    for k,chain in enumerate(t['arms']['independent']['chains']):
                        requests=chain['requests']
                        actual=by_key[ds,d['did'],j,k]
                        # Match the final completed occurrence of the recorded request sequence.
                        n_calls=sum(1+bool(q.get('direct_fallback')) for q in requests)
                        if len(actual)>=n_calls and len(requests)==1:
                            segment=actual[-n_calls:]
                            if segment[0]['usage']['prompt_tokens']==requests[0]['prompt_tokens']:
                                archived[ds][k].append(dict(seconds=sum(x['elapsed'] for x in segment),
                                    prompt=sum(x['usage']['prompt_tokens'] for x in segment),
                                    completion=sum(x['usage']['completion_tokens'] for x in segment),calls=len(segment)))
                                continue
                        archived[ds][k].append(dict(seconds=chain['latency_s'],calls=n_calls))
    return archived


def summarize(rows):
    good=[r for r in rows if 'prompt' in r]
    return dict(slots=len(rows),calls=sum(r['calls'] for r in rows),matched=len(good),
                prompt=sum(r['prompt'] for r in good),completion=sum(r['completion'] for r in good),
                mean_seconds=statistics.mean(r['seconds'] for r in rows))


def main():
    panel=read(OUT/'panel.json');bank=read(OUT/'bank.json')
    archives=archive_usage(panel); result={}
    allkeys=set()
    for ds in SETS:
        totals={}
        for split in ('cal','test'):
            ds_panel=[d for d in panel if d['ds']==ds and d['split']==split]
            rows=sum(len(d['turns']) for d in ds_panel)
            summary=dict(dialogues=len(ds_panel),turns=rows,databases=len({d['db'] for d in ds_panel}),arms={})
            if split=='test':
                summary['archived_p3']=summarize(archives[ds][2])
                summary['other_six']=summarize([r for k,x in archives[ds].items() if k!=2 for r in x])
            for a in ARMS:
                data=[];counts=Counter()
                for d in ds_panel:
                    ts=read(OUT/'trajectories'/f"{ds}-{d['did']}-{a}.json")
                    assert len(ts)==len(d['turns'])
                    for r in ts:
                        key=r['request'];allkeys.add(key)
                        info=read(OUT/'requests'/(key+'.json'))
                        data.append(dict(seconds=info['seconds'],prompt=info['usage']['prompt_tokens'],
                                         completion=info['usage']['completion_tokens'],calls=1))
                        counts[r['reason']]+=1
                summary['arms'][a]=dict(cost=summarize(data),outcomes=counts)
            totals[split]=summary
        result[ds]=totals
    selected={s:{d['db'] for d in panel if d['split']==s} for s in ('cal','test')}
    training={b['db'] for b in bank}
    assert not (training&selected['cal'] or training&selected['test'] or selected['test']&selected['cal'])
    assert len(allkeys)==len(list((OUT/'requests').glob('*.json')))
    if (OUT/'stream_requests.jsonl').exists():
        original=defaultdict(list)
        with (OUT/'stream_requests.jsonl').open() as f:
            for line in map(json.loads,f):
                if line.get('state')=='complete':
                    ds,did,j,arm,k=line['key'].split(':')
                    assert arm=='fresh' and k=='2'
                    u=line['usage']
                    original[ds].append(dict(calls=1,prompt=u['prompt_tokens'],completion=u['completion_tokens'],
                                             seconds=line['elapsed']))
        for ds in SETS:
            turns=[r for path in (OUT/'original').glob(ds+'-*.json') for r in read(path)]
            assert len(turns)==result[ds]['test']['turns']==len(original[ds])
            result[ds]['test']['fresh_p3']=summarize(original[ds])
            result[ds]['test']['reproduction']={k:sum(r[k] for r in turns)
                                                for k in ('same_request','same_sql','same_response')}
    result['physical_requests']=len(allkeys)
    result['attempts']=sum(read(OUT/'requests'/(k+'.json'))['attempts'] for k in allkeys)
    result['database_partition']={k:sorted(v) for k,v in dict(selected,train=training).items()}
    write(OUT/'cost.json',result)


if __name__=='__main__':
    main()
