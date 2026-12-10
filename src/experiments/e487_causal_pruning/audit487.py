"""Verify end-to-end denominators, interactions, historical overlap and where the receiver's votes land."""
from collections import Counter,defaultdict
from math import comb
from pathlib import Path
import json
import sys

HERE=Path(__file__).resolve().parent
ALL=('archive','control','shared')


def read(path):
    return json.loads(path.read_text())


def flips(pairs):
    return [sum(x>y for x,y in pairs),sum(y>x for x,y in pairs)]


def audit(design,ds):
    folder=HERE if design=='487' else HERE.parent/'e488_rewrite_replacement'
    r=read(folder/f'report_{ds}.json')
    rows=read(folder/f'paired_{ds}.json')
    grouped=defaultdict(list)
    for row in rows:
        grouped[row['did']].append(row)
    old=HERE.parent/('e485_shared_conditions' if design=='487' else 'e484_ingredient_crossover')
    known={x['did'] for x in read(old/(('clean_' if design=='487' else 'plan_')+ds+'.json'))}
    known.update(x['did'] for x in read(HERE.parent/'e479_constraint_sharing'/f'six_{ds}.json')['cases'])
    comparisons={}
    for k,e in r['effects'].items():
        a,b=k.split('-')
        assert e['metrics']['QM-ts']==flips([(x['labels'][a]['ts'],x['labels'][b]['ts']) for x in rows])
        im={d:tuple(all(x['labels'][arm]['ts'] for x in dialog) for arm in (a,b)) for d,dialog in grouped.items()}
        assert e['metrics']['IM-ts']==flips(list(im.values()))
        w,l=e['metrics']['IM-ts']
        comparisons[k]=dict(im_wins=[d for d,(x,y) in im.items() if x>y],im_losses=[d for d,(x,y) in im.items() if x<y],
                            p_exact_im=min(1,2*sum(comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l)),
                            outside_prior_panel_im=flips([v for d,v in im.items() if d not in known]),
                            outside_prior_panel_qm=flips([(x['labels'][a]['ts'],x['labels'][b]['ts']) for x in rows if x['did'] not in known]))
    landing=defaultdict(Counter)
    for x in rows:
        if not (x['gates']['control'] and x['gates']['shared']):
            continue
        g=x['gates']['shared']
        k=g['receiver']
        pair=tuple(int(x['coverage'][a][k]) for a in ('control','shared'))
        finals=tuple(int(x['labels'][a]['ts']) for a in ('control','shared'))
        c=landing['receiver_%d_to_%d'%pair]
        c['rounds']+=1
        c['submit_%d_to_%d'%finals]+=1
        if pair==(0,1):
            c['previously_uncovered']+=not any(x['coverage']['control'])
            c['previously_correct']+=finals[0]
    by_arm={}
    for a in ('control','shared'):
        c=Counter()
        req=Counter()
        for did,suffix in grouped.items():
            events=read(folder/'dialogs'/f'{ds}-{did}.json')['turns']
            for t in events:
                if design=='487':
                    for call in t['arms'][a]['requests'].values():
                        req[call['path']]+=1
                else:
                    req['waves_requests/'+ds+'/'+t['arms'][a]['request']+'.json']+=1
            for x in suffix:
                g=x['gates'][a]
                if not g:
                    continue
                k=g['receiver']
                cov=x['coverage'][a]
                c['trigger']+=1
                c['receiver_correct']+=cov[k]
                c['unique_correct_receiver']+=cov[k] and sum(cov)==1
                c['receiver_correct_submission_wrong']+=cov[k] and not x['labels'][a]['ts']
                c['receiver_correct_archive_wrong']+=cov[k] and not x['labels']['archive']['ts']
                c['archive_already_correct']+=x['labels']['archive']['ts']
                c['archive_covered_missed']+=any(x['coverage']['archive']) and not x['labels']['archive']['ts']
                c['archive_all_wrong']+=not any(x['coverage']['archive'])
                src,op=g['source'],g['opposition']
                c['source_and_receiver_correct_all_opposing_wrong']+=cov[k] and cov[src] and not any(cov[j] for j in op)
                c['source_and_receiver_wrong_any_opposing_correct']+=not cov[k] and not cov[src] and any(cov[j] for j in op)
        usage=Counter()
        for p,n in req.items():
            v=read((HERE.parent if design=='487' else folder)/p)['usage']
            for metric in ('prompt_tokens','completion_tokens'):
                usage[metric]+=n*v[metric]
        by_arm[a]=dict(receiver=c,requests=sum(req.values()),tokens=usage)
    inter={}
    for cut in ('one','two','strong','probe'):
        inter[cut]={}
        for m in ('QM-ts','IM-ts'):
            def net(k):
                w,l=r['effects'][k]['metrics'][m]
                return w-l
            inter[cut][m]=net('shared_'+cut+'-shared')-net('control_'+cut+'-control')
    out=dict(matched_receiver_transitions=landing,comparisons=comparisons,arm_audit=by_arm,interaction_net=inter)
    (folder/f'audit_{ds}.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
    print(design,ds,by_arm,inter,flush=True)


if __name__=='__main__':
    audit(*sys.argv[1:])
