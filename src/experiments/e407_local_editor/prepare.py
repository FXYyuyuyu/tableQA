from collections import Counter, defaultdict
from contextlib import closing
import sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from common import *
sys.path.insert(0,str(EXPS/'e398_followup_ties'))
from review import dialogues, load


@lru_cache(None)
def samples(ds,db,table):
    if not any(f.startswith(table.casefold()+'.') for f in schema(ds,db)[1]):
        return ''
    with closing(db_connect(ds,db)) as con:
        con.text_factory = lambda b:b.decode(errors='replace')
        quoted = '"'+table.replace('"','""')+'"'
        cursor = con.execute('SELECT * FROM '+quoted+' LIMIT 2')
        rows = cursor.fetchall()
        return '; '.join(c[0]+'='+','.join(str(r[i])[:32] for r in rows) for i,c in enumerate(cursor.description)
                         if rows and i<14)


def main():
    cache, em = load()
    bank, panel = [], []
    for ds in SETS:
        gold = {(x['did'],x['tid']):x['gold'] for x in read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')}
        cal = defaultdict(list)
        all_rows = list(dialogues(ds,cache,em))
        for rows in all_rows:
            db, did = rows[0]['db'],rows[0]['did']
            if fold(db)==1:
                cal[db].append(did)
        ids = {min(ids,key=lambda i:digest(f'e407|{ds}|{i}')) for ids in cal.values()}
        for rows in all_rows:
            db, did = rows[0]['db'],rows[0]['did']
            f = fold(db)
            if f==1 and did not in ids:
                continue
            dest = []
            for j,r in enumerate(rows):
                if f>=2:
                    target = gold[did,j]
                    seen = set()
                    for k,seed in enumerate(r['sql']):
                        label = 'keep' if r['lab'][k]['ts'] else action(seed,target)
                        if label not in ('keep','filter','projection') or label in seen or (label=='keep' and not r['lab'][k]['ts']):
                            continue
                        seen.add(label)
                        bank.append(dict(ds=ds,db=db,did=did,tid=j,prev=rows[j-1]['q'] if j else '',
                                         previous_sql=rows[j-1]['sql'][k] if j else '', q=r['q'],seed=seed,action=label,
                                         result=seed if label=='keep' else target))
                    continue
                other=[k for k in range(7) if k!=2]
                votes=Counter(r['sig'][k] for k in other if r['sig'][k] is not None)
                idx=max(other,key=lambda k:votes.get(r['sig'][k],0))
                seed=r['sql'][idx]
                tables=list(dict.fromkeys(n.name for n in tree(seed).find_all(exp.Table))) if tree(seed) is not None else []
                dest.append(dict(q=r['q'],seed=seed,slot=idx,votes=votes.get(r['sig'][idx],0),
                                 values='\n'.join(t+': '+samples(ds,db,t) for t in tables[:3])))
            if dest:
                panel.append(dict(ds=ds,db=db,did=did,split='test' if f==0 else 'cal',turns=dest))
    mat=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
    matrix=mat.fit_transform([b['q'] for b in bank])
    for d in panel:
        for r in d['turns']:
            ranked=np.argsort(-(matrix @ mat.transform([r['q']]).T).toarray().ravel(),kind='stable')
            seen={words(r['q'])}
            by_action={}
            for idx in ranked:
                x=bank[idx]
                if x['action'] in by_action or words(x['q']) in seen:
                    continue
                assert fold(x['db'])>=2 and x['db']!=d['db']
                by_action[x['action']]=int(idx)
                seen.add(words(x['q']))
                if len(by_action)==3:
                    break
            assert len(by_action)==3
            r['demos']=[by_action[a] for a in ('keep','filter','projection')]
    write(OUT/'bank.json',bank)
    write(OUT/'panel.json',panel)
    print('bank',Counter(x['action'] for x in bank),'panel',Counter((d['ds'],d['split']) for d in panel))


if __name__=='__main__':
    main()
