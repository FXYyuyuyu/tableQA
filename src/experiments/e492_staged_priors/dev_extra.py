from dev492 import H,X,ev,execute,request_arm,httpx,ThreadPoolExecutor,os,copy,json
from priors import read,write,projection,ROOT,Counter,defaultdict,FeatureUnion,TfidfVectorizer,np

def predict(ds,rows):
    refs=read(next(X.glob('e422*/paired_dev_'+ds+'.json')))
    train=[(d['database_id'],b['utterance'],projection(a['query']),projection(b['query'])) for d in read(ROOT/'data'/ds/'train.json') for a,b in zip(d['interaction'],d['interaction'][1:])]
    assert not {r[0] for r in train}&{r['db'] for r in rows}
    vec=FeatureUnion([('words',TfidfVectorizer(ngram_range=(1,2))),('chars',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,4),min_df=2))])
    ft=vec.fit_transform([r[1] for r in train])
    scores=(vec.transform([r['q'] for r in rows])@ft.T).toarray()
    out=[]
    for i,r in enumerate(rows):
        prev=projection(refs[i-1]['sql']) if r['tid'] else 'unknown'
        ids=np.argsort(-(scores[i]+.2*np.array([t[2]==prev for t in train])),kind='stable')[:5]
        out.append(Counter(train[k][3] for k in ids).most_common(1)[0])
    return out

def tables(rows,formal,ds,S,r4):
    from uncast import uncast
    folder=H/'dev'/ds
    out={'typed_select':(rows,formal)}
    for arm in ev.ARMS:out[arm]=copy.deepcopy((rows,formal))
    pred=predict(ds,rows);jobs=[];ledger={};calls=0;counts=Counter()
    for i,r in enumerate(rows):
        did,t,db=r['did'],r['tid'],r['db']
        if not t:questions=[]
        questions.append(r['q'])
        cs=r['cands']
        evidence=[execute(ds,db,c['sql'])[:2] for c in cs]
        def clusters(slots):
            by=defaultdict(list)
            for k in slots:
                _,sig=evidence[k]
                if sig is not None:by[sig].append(k)
            return sorted(by.values(),key=lambda g:-len(g))
        def weak(gs):
            return t and gs and (evidence[gs[0][0]][0]=='empty' or (len(gs)>1 and len(gs[1])>=2 and len(gs[0])-len(gs[1])<=1))
        full=clusters(range(7)); label,conf=pred[i]
        if weak(full) and len(full)>1 and conf>=4:
            matches=[[k for k in g if projection(cs[k]['sql'])==label] for g in full[:2]]
            if bool(matches[0])!=bool(matches[1]):
                k=(matches[0] or matches[1])[0]
                for table in out['prior']:table[i]['cands'].append(dict(table[i]['cands'][k],slot=7))
                counts['prior']+=1
        slots=[1,2,4,5,6]
        for pos,k in enumerate((0,3)):
            g=clusters(slots);v=[len(x) for x in g]+[0,0]
            if v[0]-v[1]>2-pos:break
            slots.append(k)
        slots.sort()
        for k in slots:
            calls+=t-ledger.get((did,k),-1)
            ledger[did,k]=t
        for mode in ('stage','stage_direct'):
            for view in out[mode]:view[i]['cands']=[view[i]['cands'][k] for k in slots]
        if weak(clusters(slots)):
            jobs.append((i,dict(did=did,db=db,questions=questions.copy())))
    with httpx.Client(timeout=180,trust_env=False) as client, ThreadPoolExecutor(24) as pool:
        def gen(job):
            i,r=job;f=request_arm(client,ds,folder,{},r,'direct')[2]
            return i,read(folder/f)['sql']
        for i,s in pool.map(gen,jobs):
            db=rows[i]['db'];_,(p,hit)=S._prep_one((s,db));rep=S.rep(s,db)
            for table,c in zip(out['stage_direct'],[dict(sql=p,raw=s,r4=hit),dict(sql=uncast(r4.get((rep,db),rep)),raw=rep,r4=(rep,db) in r4)]):
                table[i]['cands'].append(dict(c,slot=7))
    write(H/f'extra_counts_{ds}.json',dict(stage_charged=calls,additional=len(jobs),prior=counts['prior']))
    return out

if __name__=='__main__':
    ev.OUTPUT=H/'extra';ev.OUTPUT.mkdir(exist_ok=True);ev.ARMS=['prior','stage','stage_direct']
    import shutil
    if not (ev.OUTPUT/'work_cache.pkl').exists():shutil.copy2(H/'dev/work_cache.pkl',ev.OUTPUT/'work_cache.pkl')
    os.environ.update(EXPERIMENT_OUT=str(ev.OUTPUT),EXPERIMENT_MODES=','.join(['baseline','typed_select',*ev.ARMS]))
    ev.build_tables=tables
    def record(report,data,work):
        for ds,d in data.items():write(ev.OUTPUT/f'final_{ds}.json',d['final'])
        from dev492 import original_record
        original_record(report,data,work)
    ev.record_results=record
    ev.run()
