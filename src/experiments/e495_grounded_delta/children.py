"""Apply a new condition to the two displayed result sets without modifying the chains."""
from probe import *
from concurrent.futures import ProcessPoolExecutor
def projected_columns(ds,db,sql):
    with sqlite3.connect(dbpath(ds,db).resolve().as_uri()+'?mode=ro',uri=True) as con:
        deadline=time.monotonic()+2;con.set_progress_handler(lambda:time.monotonic()>deadline,5000)
        try:return [c[0] for c in con.execute('SELECT * FROM ('+sql.strip().rstrip(';')+') LIMIT 0').description]
        except sqlite3.Error:return []
def child(ds,db,sql,f,counting):
    shape0=shape(ds,db,sql)
    if not shape0:return
    original=sql.strip().rstrip(';');cols=projected_columns(ds,db,original)
    if len(cols)!=len(shape0[1]):return
    t,c,v=f;fk,_=meta(ds,db);clauses=[]
    literal=exp.Literal.string(v).sql(dialect='sqlite')
    for j,k in enumerate(shape0[1]):
        if not k:continue
        if k==(t,c):clauses.insert(0,f'prev.{quote(cols[j])}={literal}');continue
        keys=[k] if k[0]==t else [p for link in fk if k in link for p in link if p[0]==t]
        for anchor in sorted(keys):
            if unique(ds,db,anchor):
                clauses.append(f'prev.{quote(cols[j])} IN (SELECT {quote(anchor[1])} FROM {quote(t)} WHERE {quote(c)}={literal})')
    if not clauses:return
    projection='COUNT(*)' if counting else 'prev.*'
    untouched=f'SELECT {projection} FROM ({original}) AS prev'
    options=[]
    for predicate in dict.fromkeys(clauses):
        candidate=untouched+' WHERE '+predicate
        sig=signature(ds,db,candidate)
        if sig is None:return
        options.append((candidate,sig))
    if len({sig for _,sig in options})!=1:return
    return options[0][0],untouched,options[0][1]!=signature(ds,db,untouched)
def run_children(ds,split):
    cases=read(H/f'{split}_{ds}.json')['events']
    rows_in=list(inputs(ds) if split=='train' else dev_rows(ds))
    # Isolate official label imports from the legacy modules that use the name "history".
    jobs={};events=[];stats=Counter()
    for e in cases:
        if len(e['prior'])!=2 or not re.search(r'\b(these|those|them|their|which|among|ones)\b',e['q'],re.I):continue
        r,_=rows_in[e['i']];db=r['db'];counting=bool(re.search(r'\b(how many|number of|count)\b',e['q'],re.I))
        qfacts={tuple(c['f']) for c in e['cards'] if c['unique']}
        donor={tuple(c['f']) for c in e['cards'] if any(material(ds,db,r['sqls'][k],tuple(c['f'])) for k in c['voters'])}
        routes={}
        for arm,fs in [('word',qfacts),('with_donor',qfacts or donor)]:
            if len(fs)!=1:continue
            f=next(iter(fs))
            opts=[child(ds,db,s,f,counting) for s in e['prior']]
            if not any(opts):continue
            routes[arm]=opts
        if not routes:continue
        gold=(read_meta[ e['i']]['gold'] if split=='train' else r['gold'])
        for pair in routes.values():
            for option in pair:
                if option:
                    for s in option[:2]:jobs[split,ds,db,s,gold]=True
        events.append(dict(i=e['i'],did=e['did'],tid=e['tid'],q=e['q'],db=db,base=r['base'],covered=any(r['correct']),gold=gold,routes=routes))
    # Labels are computed after routes are final, in a fresh interpreter.
    path=H/f'grade_{split}_{ds}.json';write(path,list(jobs))
    import subprocess
    subprocess.run([sys.executable,str(H/'labels.py'),str(path)],check=True)
    scores={tuple(k):v for k,v in read(path.with_suffix('.labels'))}
    rows=[dict(did=r['did'],base=r['base'],word=r['base'],with_donor=r['base']) for r,_ in rows_in]
    for e in events:
        e['results']={}
        for arm,opts in e.pop('routes').items():
            flags=[];sigs=[]
            for opt in opts:
                if not opt:flags.append(None);sigs.append(None);continue
                s,base,changed=opt
                key=lambda sql:(split,ds,e['db'],sql,e['gold'])
                flags.append(dict(child=s,ts=scores[key(s)],unfiltered_ts=scores[key(base)],effect=changed))
                sigs.append(signature(ds,e['db'],s))
            won=any(x and x['ts'] and x['effect'] for x in flags)
            stats[arm+'_addressed']+=1;stats[arm+'_correct_effective']+=bool(won)
            stats[arm+'_new_coverage']+=bool(won and not e['covered'])
            stats[arm+'_rescues_available']+=bool(won and not e['base'])
            # Both independently derived alternatives agree and both changed on the database.
            if all(x and x['effect'] for x in flags) and sigs[0]==sigs[1] and sigs[0][1]:
                stats[arm+'_agreement']+=1
                rows[e['i']][arm]=flags[0]['ts']
            e['results'][arm]=flags
    write(H/f'children_{split}_{ds}.json',dict(stats=stats,scores={a:paired(rows,'base',a) for a in ('word','with_donor')},events=events))
if __name__=='__main__':
    ds,split=sys.argv[1:3]
    read_meta=read(next(X.glob('e383*/pool_'+ds+'_scoped_values.json'))) if split=='train' else []
    run_children(ds,split)
