"""Audit scaffold repairs and test strictly bound transfer of the receiver's output columns."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=next(HERE.parent.glob('e507_*'))
sys.path.insert(0,str(OLD))
from experiment507 import BASE,SLOTS,components,exp,generated_signature,read,sig,sources,sqlglot,summarize,winner
from build import schema

def parts(ds,db,s):
    c=components(ds,db,s)
    return c if c and len(c[0])==1 else None

def transfer(ds,db,source,target):
    c=parts(ds,db,source)
    if not c or not c[0][0]:return
    t=sqlglot.parse_one(target,read='sqlite')
    if not isinstance(t,exp.Select):return
    by_table={}
    for table in t.find_all(exp.Table):
        key=table.name.lower()
        if key in by_table:return
        by_table[key]=table.alias_or_name
    outputs=[]
    distinct=c[0][0][0].upper()=='DISTINCT'
    for value in c[0][0][int(distinct):]:
        col=sqlglot.parse_one(value,read='sqlite')
        if not isinstance(col,exp.Column) or col.table not in by_table or col.name not in schema(ds,db).get(col.table,()):return
        outputs.append(exp.column(col.name,table=by_table[col.table],quoted=True))
    if not outputs:return
    t.set('expressions',outputs)
    t.set('distinct',exp.Distinct() if distinct else None)
    return t.sql(dialect='sqlite')

def run(ds,split):
    _,_,pool,meta=sources(ds,split)
    fs=read(BASE/f'features_{split}_{ds}.json')
    jobs=set(); decisions=[];audits={}
    for h,suffix in [('questions','_questions'),('sql','')]:
        d=read(OLD/f'result_{split}_{ds}{suffix}.json')
        lookup={(e['i'],e['arm']):e for e in d['details']}
        stats=Counter()
        for (i,arm),direct in lookup.items():
            if arm!='direct':continue
            r=fs[i];db=r['db'];donor=direct['draft'];hole=lookup[i,'hole']
            sqls=pool[i]['sqls'];six=[sig(ds,db,sqls[k]) for k in SLOTS]
            donor_slot=SLOTS[winner(six)]
            assert sqls[donor_slot]==donor
            cy=bool(r['flags'][donor_slot])
            dc,hc,sc=[parts(ds,db,s) for s in (direct['sql'],hole['sql'],donor)]
            if hole['y'] and not direct['y']:
                stats['receiver_wins']+=1
                stats['already_correct_donor']+=cy
                stats['matches_donor_projection']+=bool(hc and hc[0]==sc[0])
                stats['fixes_nonprojection_components']+=bool(dc and hc and dc[1:]!=sc[1:] and hc[1:]==sc[1:])
            candidate=transfer(ds,db,direct['sql'],donor)
            signature=generated_signature(ds,db,candidate) if candidate else None
            if signature is None or candidate==donor:candidate=None
            job=(split,ds,db,candidate,meta[i]['gold'])
            if candidate:jobs.add(job)
            decisions.append((h,i,job,six,cy,d['rows'][i]['base'],d['rows'][i]['seven'],signature))
        audits[h]=stats
    path=HERE/f'jobs_{split}_{ds}.json';path.write_text(json.dumps(sorted(jobs)))
    subprocess.run([sys.executable,str(BASE/'grade_six.py'),str(path)],check=True)
    labels={tuple(k):v['ts'] for k,v in read(path.with_suffix('.labels'))}
    report={}
    for h in audits:
        records=[];accepted=Counter(); panel={i:(job,six,cy,base,seven,sg) for hh,i,job,six,cy,base,seven,sg in decisions if hh==h}
        for i,row in enumerate(d['rows']):
            base=row['base'];seven=row['seven']; vote=seven;direct=base
            if i in panel:
                job,six,cy,base,seven,sg=panel[i]
                vote=cy  # Fall back to the six available slots within seven calls.
                if job[3]:
                    y=bool(labels[job]);direct=y;accepted['executable']+=1;accepted['donor_win']+=y and not cy;accepted['donor_loss']+=cy and not y
                    accepted['new_cover']+=y and not any(fs[i]['flags'])
                    g=list(six);g.insert(3,sg);k=winner(g);vote=y if k==3 else bool(fs[i]['flags'][k])
            records.append(dict(db=row['db'],did=row['did'],tid=row['tid'],base=base,seven=seven,vote=vote,direct=direct))
        report[h]=dict(audit=audits[h],counts=accepted,versus_e498=summarize(records),versus_seven=summarize([dict(db=r['db'],did=r['did'],tid=r['tid'],base=r['seven'],vote=r['vote']) for r in records]))
    (HERE/f'result_{split}_{ds}.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run(*sys.argv[1:])
