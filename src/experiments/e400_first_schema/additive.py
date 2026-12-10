import json
import re
from collections import Counter
from selection import OUT,load,dialogues,query,exp,words,scored

def fields(ast):
    if ast is None:return None
    cols=[c.unalias() for c in ast.expressions]
    if not cols or not all(isinstance(c,exp.Column) for c in cols):return None
    return {(c.table,c.name) for c in cols}

def choose(r,k,previous,stats):
    if not re.search(r'\b(?:also\s+(?:show|include|list|display|give)|(?:show|include|list)\b.{0,80}\bas well|in addition to)\b',r['q'],re.I):return k
    stats['cue']+=1
    old=fields(previous);pool=[query(r['ds'],r['db'],s) if sig is not None else None for s,sig in zip(r['sql'],r['sig'])]
    if not old or pool[k] is None:return k
    current=fields(pool[k]);tokens=set(words(r['q']))
    if not current or (old<=current and current-old):return k
    def body(a):
        b=a.copy();b.set('expressions',[exp.Star()]);return b
    source=body(pool[k]);alternatives=[]
    for j,a in enumerate(pool):
        out=fields(a)
        if not out or not old<=out or len(out-old)!=1 or body(a)!=source:continue
        _,new=(out-old).pop()
        if set(words(new)) and set(words(new))<=tokens:alternatives.append(j)
    if len({pool[j].sql() for j in alternatives})==1:return alternatives[0]
    return k

def main():
    meta=json.loads((OUT/'meta_report.json').read_text());cache,em=load();report={}
    for ds in ('sparc','cosql'):
        events={(e['did'],e['tid']):e for e in meta[ds]['events']}
        location=next(e['db'] for e in meta['sparc']['events'] if e['q']=='Please also show the donor name.')
        rows=[];switches=[];counts={a:Counter() for a in ('baseline','meta')}
        for seq in dialogues(ds,cache,em):
            prev={'baseline':None,'meta':None}
            for r in seq:
                k=r['k'];e=events.get((r['did'],r['j']))
                km=r['sql'].index(e['after']) if e else k
                row=dict(did=r['did'],db=r['db'])
                for arm,slot in [('baseline',k),('meta',km)]:
                    j=choose(r,slot,prev[arm],counts[arm]);prev[arm]=query(ds,r['db'],r['sql'][j])
                    row[arm]=r['lab'][slot];row[arm+'_add']=r['lab'][j]
                    if j!=slot:switches.append(dict(arm=arm,did=r['did'],db=r['db'],tid=r['j'],q=r['q'],before=r['sql'][slot],after=r['sql'][j],old=r['lab'][slot],new=r['lab'][j]))
                rows.append(row)
        report[ds]=dict(diagnosis_db=location,counts=counts,events=switches,metrics={a:scored(rows,a+'_add',a) for a in counts},outside_source_db={a:scored([r for r in rows if r['db']!=location],a+'_add',a) for a in counts})
        print(ds,counts,len(switches),flush=True)
    (OUT/'additive_report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
