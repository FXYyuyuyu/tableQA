from dev_extra import X,H,projection,predict,read,write,Counter
from report492 import paired
def diagnose(ds):
    raw=read(next(X.glob('e273*/cache_dev_e335ng_'+ds[0]+'.json')))
    preds=predict(ds,raw)
    canon=read(next(X.glob('e422*/paired_dev_'+ds+'.json')))
    projection_counts=Counter()
    pool=read(H/'dev'/f'paired_{ds}.json')
    for i,(r,(label,n)) in enumerate(zip(raw,preds)):
        if r['tid']:
            answer=projection(r['gold'])
            projection_counts['followups']+=1
            projection_counts['retrieval']+=label==answer
            projection_counts['keep_public']+=projection(canon[i-1]['sql'])==answer
            projection_counts['always_named']+=answer=='named'
            if not canon[i]['after']['ts'] and pool[i]['arms']['typed_select']['support']:
                projection_counts['wrong_covered']+=1
                projection_counts['wrong_covered_same_type']+=answer==projection(canon[i]['sql'])
                projection_counts['wrong_covered_same_named']+=answer==projection(canon[i]['sql'])=='named'
    facts=read(H/f'stage_facts_{ds}.json')
    public=read(H/f'stage_public_{ds}.json')
    for f,p in zip(facts,public):
        assert (f['did'],f['tid'],f['trigger'])==(p['did'],p['tid'],p['trigger'])
        f['public']=p['ts']
    return dict(dev_projection=projection_counts,facts_vs_public=paired(facts,'public','ts'),facts_vs_seven=paired(facts,'base','ts'))
if __name__=='__main__':write(H/'diagnose.json',{ds:diagnose(ds) for ds in ('sparc','cosql')})
