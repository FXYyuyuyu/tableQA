"""Gold-assisted audit of evidence novelty among covered selection mistakes."""
from novelty import *
def run_diag(ds,split):
    src=read(next(X.glob('e383*/pool_'+ds+'_scoped_values.json'))) if split=='train' else read(next(X.glob('e273*/cache_dev_e335ng_'+ds[0]+'.json')))
    sqls=read(next(X.glob('e448*/calibration_'+ds+'.json'))) if split=='train' else read(H/f'dev_sql_{ds}.json')
    canonical=read(next(X.glob('e422*/paired_'+split+'_'+ds+'.json')))
    if split=='dev':
        for r,g in zip(sqls,read(next(X.glob('e492*/dev/paired_'+ds+'.json')))):r['flags']=g['arms']['typed_select']['slots']
    events={e['i']:e for e in read(H/f'{split}_{ds}.json')['events']};tot=Counter();cases=[]
    for i,(srcrow,ss,ref) in enumerate(zip(src,sqls,canonical)):
        if not ref['tid']:continue
        assert (ss['did'],ss['tid'])==(ref['did'],ref['tid'])
        flags=ss['flags'];covered_wrong=not ref['after']['ts'] and any(flags)
        if not covered_wrong:continue
        tot['covered_wrong']+=1
        if i not in events:continue
        e=events[i];tot['matched_word']+=1
        tags=set();db=e['db'];golds=annotated(ds,db,srcrow['gold']);basefilters=donor_filters(ds,db,ref['sql'])
        for c in e['cards']:
            f=tuple(c['f']); equiv={f}|bridges(ds,db,f)
            if not equiv&golds:continue
            tags.add('gold_binding')
            good={j for j in c['voters'] if material(ds,db,ss['sqls'][j],f)}
            if not good:continue
            tags.add('verified_donor')
            if any(flags[j] for j in good):tags.add('correct_candidate_uses')
            if equiv & basefilters.keys():tags.add('also_in_wrong_submission')
            elif missing(ds,db,ref['sql'],f) and any(flags[j] for j in good):tags.add('distinguishes_correct_candidate')
        tot.update(tags)
        if tags:cases.append(dict(did=e['did'],tid=e['tid'],q=e['q'],tags=sorted(tags)))
    write(H/f'addressable_{split}_{ds}.json',dict(stats=tot,cases=cases))
if __name__=='__main__':run_diag(*sys.argv[1:3])
