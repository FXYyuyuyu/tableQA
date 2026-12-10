"""Freeze candidate features and independent TS labels for selector replay."""
import itertools,json,re,sqlite3,sys,time
from collections import Counter
from functools import lru_cache
from pathlib import Path
HERE=Path(__file__).resolve().parent
X=HERE.parent
sys.path.insert(0,str(next(X.glob('e497_*'))))
from replay import sources,parts,signature,read,cues,features
from experiment import bindings,parse,named
from common479 import snapshots,RESET
from probe import sqlglot,exp,dbpath,quote,schema

REF=re.compile(r'\b(these|those|them|their|its|among|same|above|previous)\b',re.I)
def components(ds,db,s):
    try:
        tree=sqlglot.parse_one(s,read='sqlite')
        selections=list(tree.find_all(exp.Select))
        if not selections:return
        result=[[] for _ in range(5)]
        for sel in selections:
            aliases={t.alias_or_name.lower():t.name.lower() for t in sel.find_all(exp.Table) if t.find_ancestor(exp.Select) is sel}
            def norm(x):
                if isinstance(x,exp.Table):return exp.to_table(x.name.lower())
                if isinstance(x,exp.Column):
                    owners=[t for t in aliases.values() if x.name.lower() in schema(ds,db).get(t,())]
                    owner=aliases.get(x.table.lower()) or (owners[0] if not x.table and len(owners)==1 else x.table.lower())
                    return exp.column(x.name.lower(),table=owner or None)
                return x
            def txt(nodes):return tuple(n.transform(norm).sql(dialect='sqlite',normalize=True) for n in nodes if n is not None)
            result[0].append(txt([sel.args.get('distinct')]+[n.unalias() for n in sel.expressions]))
            result[1].append(txt([sel.args.get('where'),sel.args.get('having')]))
            result[2].append(txt([sel.args.get('from_') or sel.args.get('from')]+list(sel.args.get('joins') or [])))
            result[3].append(txt([sel.args.get(k) for k in ('group','order','limit','offset')]))
        result[4]=[(x.key,x.args.get('distinct')) for x in tree.walk() if isinstance(x,(exp.Union,exp.Intersect,exp.Except))]
        return result
    except (ValueError,sqlglot.errors.SqlglotError):return

@lru_cache(None)
def shadow(ds,db):
    con=sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True)
    for t, in con.execute("select name from main.sqlite_master where type='table' and name not like 'sqlite_%'").fetchall():
        ident=quote(t)
        try:
            con.execute('select rowid from main.'+ident+' limit 0')
            con.execute(f'create temp view {ident} as select * from main.{ident} where rowid % 5 != 0')
        except sqlite3.Error:pass
    return con

@lru_cache(16000)
def perturbed(ds,db,s):
    con=shadow(ds,db);end=time.monotonic()+1
    con.set_progress_handler(lambda:int(time.monotonic()>end),10000)
    try:
        cur=con.execute(s);rows=cur.fetchmany(2001)
        if len(rows)<=2000:return len(cur.description),tuple(sorted(tuple(map(repr,r)) for r in rows))
    except sqlite3.Error:pass

def traces(ds,split):
    if split=='train':
        return {(str(d['did']),t['tid'] if 'tid' in t else i):[c['response'] or '' for c in t['arms']['independent']['chains']] for d in snapshots(ds) for i,t in enumerate(d['turns'])}
    config=read(next(X.glob('e394*/audit_report.json')))['datasets'][ds]['runs'][:7]
    data={}
    for k,item in enumerate(config):
        with (X.parent/'runs'/item['run']/'traces.jsonl').open() as f:
            for r in map(json.loads,f):
                data.setdefault((str(r['dialog_id']),r['turn_id']),['']*7)[k]=r['response'] or ''
    return data

def build(ds,split):
    _,base,pool,meta=sources(ds,split)
    grades=read(next(X.glob('e492*/dev/paired_'+ds+'.json'))) if split=='dev' else pool
    texts=traces(ds,split); out=[]
    e497=read(next(X.glob('e497*/'+split+'_'+ds+'.json')))
    grounded={e['i']:e['picks']['grounded'] for e in e497['changes']}
    for i,(b,p,m,g) in enumerate(zip(base,pool,meta,grades)):
        did,tid,db=b['did'],b['tid'],b['db'];q=m['q'].rsplit('|',1)[-1]
        assert all((str(x['did']),x['tid'])==(str(did),tid) for x in (p,m,g))
        flags=list(g['arms']['typed_select']['slots'] if split=='dev' else g['flags'])
        sql=p['sqls'];bs=b['sql'];sig=signature(ds,db,bs);inc=b['after']['ts']
        sigs=[signature(ds,db,s) for s in sql]
        groups={}
        for k,v in enumerate(sigs):
            if v is not None:groups.setdefault(v,[]).append(k)
        old=prev if tid else [];oldbs=prevbs if tid else ''
        hasref=bool(REF.search(q) and not RESET.search(q))
        inter=bool(tid and not inc and any(flags));diff=[]
        if inter:
            a=components(ds,db,bs)
            for k in range(7):
                if flags[k]:
                    z=components(ds,db,sql[k])
                    if a and z:diff.append([j for j in range(5) if a[j]!=z[j]])
        decl=[bindings(s,ds,db) for s in texts[str(did),tid]]
        bp=parse(ds,db,bs); options=[];nextprev=[]
        for j,(v,slots) in enumerate(sorted(groups.items(),key=lambda x:(-len(x[1]),x[1][0]))):
            isbase=v==sig; s=bs if isbase else sql[slots[0]]
            a=parts(ds,db,s);filters=set(a[1]) if a else set()
            values={x for row in v[1] for x in row if x!='None'}
            nextprev.append((values,filters))
            trans=[]
            for pv,pf in old:
                overlap=len(values&pv)/max(1,len(values|pv))
                carry=len(filters&pf)/max(1,len(pf))
                trans.append([round(overlap,5),round(carry,5)])
            sh=[perturbed(ds,db,sql[k]) for k in slots]
            stability=max(Counter(x for x in sh if x is not None).values(),default=0)/len(slots)
            rep=inc if isbase else bool(flags[slots[0]])
            options.append(dict(slots=slots,base=isbase,y=rep,empty=not v[1],cols=v[0],stability=stability,
                cue=bool(a and cues(q) and cues(q)<=features(a)),trans=trans,keep=bool(oldbs and filters&oldbs)))
        # Strict same scaffold, compare each alternative slot with the formal incumbent.
        fields=[]
        baseidx=next((j for j,c in enumerate(options) if c['base']),-1)
        if tid and bp and baseidx in (0,1) and len(options)>1:
            for k in options[1-baseidx]['slots']:
                ap=parse(ds,db,sql[k])
                if not ap or bp[0]!=ap[0]:continue
                add=set(ap[1])-set(bp[1]);drop=set(bp[1])-set(ap[1])
                if not add or not all(named(f,q) for f in add) or any(named(f,q) for f in drop):continue
                donors=[z for z,dspec in enumerate(decl) if z not in options[1-baseidx]['slots'] and add<=dspec and not drop&dspec]
                if donors:fields.append([k,donors])
        # Precision of declared fields among slots making a verifiable plain projection.
        gold=parse(ds,db,m['gold']);precision=[]
        for d in decl:precision.append([len(d&set(gold[1])),len(d)] if d and gold else [0,0])
        prev=nextprev;bb=parts(ds,db,bs);prevbs=set(bb[1]) if bb else set()
        out.append(dict(did=did,tid=tid,db=db,base=inc,flags=flags,g=options,bi=baseidx,ref=hasref,
          diff=diff,miss=inter,fields=fields,precision=precision,anchor=grounded.get(i)))
    assert len(out)==len(base)==len(pool)==len(meta)==len(grades)
    (HERE/f'features_{split}_{ds}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':build(*sys.argv[1:])
