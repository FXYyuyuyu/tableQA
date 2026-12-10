from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json,sqlite3,sys,time,pickle
from sqlglot import exp,parse_one
H=Path(__file__).resolve().parent
E=H.parent
sys.path[:0]=[str(E/'e278_train_testsuite'),str(E/'e456_group_representative'),str(E/'e434_field_roles')]
import gen as G
from group_key import schema_map,rank
from sqlglot.errors import SqlglotError
from score_experiments import comparison,trial
from eval.exec_eval import remove_distinct,postprocess
sys.path.insert(0,str(E/'e422_observed_exclusion'))
from guard import submit
read=lambda p:json.loads(p.read_text())
meta={m['db_id']:m for ds in ('sparc','cosql') for m in read(H.parents[2]/'data'/ds/'tables.json')}
G.TB.update(meta)
@lru_cache(32768)
def features(db,s):
    try:
        t=parse_one(s,read='sqlite'); cols,links=schema_map(meta[db])
        def key(c):
            q=c.find_ancestor(exp.Select)
            tables=[v for v in q.find_all(exp.Table) if v.find_ancestor(exp.Select) is q]
            bound=[x.name.lower() for x in tables if c.name.lower() in cols.get(x.name.lower(),()) and (not c.table or x.alias_or_name.lower()==c.table.lower())]
            pair=(bound[0],c.name.lower()) if len(bound)==1 else ('?',c.name.lower())
            return links.get(pair,pair)
        g=tuple(sorted(key(c) for v in t.find_all(exp.Group) for c in v.find_all(exp.Column)))
        proj=tuple(sorted((x.unalias().key,tuple(sorted(key(c) for c in x.find_all(exp.Column)))) for x in t.selects))
        return g,proj,bool(t.args.get('distinct'))
    except (ValueError,AttributeError,TypeError,SqlglotError):return None
def quote(s):return '"'+s.replace('"','""')+'"'
def clone(con,table,criteria=None,new_fk=None):
    fields=con.execute('pragma table_info('+quote(table)+')').fetchall()
    keys=[i for i,f in enumerate(fields) if f[5]]
    if len(keys)!=1:return
    ix=keys[0];names=[f[1] for f in fields]; q=quote(table)
    where,args=('',()) if criteria is None else (' WHERE '+quote(criteria[0])+'=?',(criteria[1],))
    row=con.execute('SELECT * FROM '+q+where+' ORDER BY '+quote(names[ix])+' LIMIT 1',args).fetchone()
    if not row:return
    if isinstance(row[ix],int):new=con.execute('SELECT MAX('+quote(names[ix])+') FROM '+q).fetchone()[0]+1
    elif isinstance(row[ix],str):new=row[ix]+'_clone'
    else:return
    a=list(row);a[ix]=new
    if new_fk:a[names.index(new_fk[0])]=new_fk[1]
    try:con.execute('INSERT INTO '+q+' VALUES ('+','.join('?' for _ in a)+')',a)
    except sqlite3.Error:return
    return row[ix],new
def perturb(con,db,tables,mode):
    m=meta[db];cols=m['column_names_original'];names=m['table_names_original'];ok=0
    for x,y in m['foreign_keys']:
        i,f=cols[x];j,k=cols[y];child,parent=names[i],names[j]
        if not {child.lower(),parent.lower()}<=tables or i==j:continue
        info=con.execute('pragma table_info('+quote(parent)+')').fetchall()
        pk=[z[1].lower() for z in info if z[5]]
        if pk!=[k.lower()]:continue
        hit=con.execute('SELECT '+quote(f)+' FROM '+quote(child)+' WHERE '+quote(f)+' IS NOT NULL GROUP BY '+quote(f)+' ORDER BY COUNT(*) DESC,'+quote(f)+' LIMIT 1').fetchone()
        if not hit:continue
        if mode=='entity':
            if not any(not z[5] and any(w in z[2].upper() for w in ('TEXT','CHAR','CLOB')) for z in info):continue
            p=clone(con,parent,(k,hit[0]))
            if p:
                ok+=1
                for _ in range(3):ok+=bool(clone(con,child,(f,hit[0]),(f,p[1])))
        else:ok+=bool(clone(con,child,(f,hit[0])))
    return ok
@lru_cache(32768)
def same_ast(db,a,b):
    if a==b:return True
    sys.path.insert(0,str(E/'e149_oracle_anatomy')) if str(E/'e149_oracle_anatomy') not in sys.path else None
    import anatomy as A
    from eval.evaluation import Evaluator
    try:return bool(Evaluator().eval_exact_match(A.parsed(a,db),A.parsed(b,db)))
    except (ValueError,TypeError,AssertionError,KeyError,IndexError):return False

def work(job):
    i,db,cs,group,old,ctx=job
    forms={k:features(db,cs[k]) for k in group}
    base=dict.fromkeys(('base','clause','random','target','both','old_anchor','clone_anchor','clause_anchor','combined_anchor'),old)
    if len(set(forms.values()))<2 or None in forms.values():return base,None
    tally=[Counter(v[j] for v in forms.values()) for j in range(3)]
    score={k:sum(2*c[forms[k][j]]>len(group) for j,c in enumerate(tally)) for k in group}
    def pick(g,clause):
        if clause:g=[k for k in g if score[k]==max(score[j] for j in g)]
        return old if old in g else S.stage2([dict(slot=k,sql=cs[k],r4=R4.get((db,cs[k]),False)) for k in g],db,ctx=ctx)['slot']
    base['clause']=pick(group,True)
    seq={s:[] for s in {cs[k] for k in group}}
    tables={x.name.lower() for s in seq for x in parse_one(s,read='sqlite').find_all(exp.Table)}
    lits=G.sql_literals(cs); edits=[]
    def sig(con,s):
        start=time.monotonic();con.set_progress_handler(lambda:int(time.monotonic()-start>1),10000)
        try:
            v=con.execute(remove_distinct(postprocess(s))).fetchmany(20001)
            return tuple(sorted(tuple(sorted(map(repr,r))) for r in v)) if len(v)<=20000 else None
        except sqlite3.Error:return None
        finally:con.set_progress_handler(None,0)
    for n in range(8):
        con=G.build(db,lits,f'infer-{i}-{n}')
        try:
            orig={s:sig(con,s) for s in seq}
            if n>=6:
                edits.append(perturb(con,db,tables,['entity','child'][n-6]))
                new={s:sig(con,s) for s in seq}
            else:new=orig
            for s in seq:seq[s].append((orig[s],new[s]))
        finally:con.close()
    blocks={}
    for n,arm in enumerate(('random','target')):
        buckets=defaultdict(list)
        for k in group:
            v=tuple(pair[n] for pair in seq[cs[k]])
            if None in v:break
            buckets[v].append(k)
        else:
            gs=list(buckets.values());high=max(map(len,gs));best=[g for g in gs if len(g)==high]
            for name in ([arm,'both'] if n else [arm]):
                if len(best)>1:
                    default=base['clause'] if name=='both' else old
                    g=next((g for g in best if default in g),None)
                    if g is None:continue
                else:g=best[0]
                base[name]=pick(g,name=='both')
            blocks[arm]=gs
    # Keep the anchored +/- clause arms matched all the way through the final AST vote.
    for name,kind,anchor in [('old_anchor','random',old),('clone_anchor','target',old),('clause_anchor','random',base['clause']),('combined_anchor','target',base['clause'])]:
        base[name]=anchor
        g=next((v for v in blocks.get(kind,[]) if anchor in v),[])
        classes=[]
        for k in g:
            for members in classes:
                if same_ast(db,cs[k],cs[members[0]]):
                    members.append(k);break
            else:classes.append([k])
        if classes:
            best=max(classes,key=lambda c:(len(c),anchor in c))
            if anchor not in best:
                base[name]=S.stage2([dict(slot=k,sql=cs[k],r4=R4.get((db,cs[k]),False)) for k in best],db,ctx=ctx)['slot']
    return base,dict(groups=blocks,edits=edits,score=score)
def run():
    global S,R4
    systems=rank.E.load_frozen()
    cache=pickle.loads((E/'e392_history_factorial/candidate_cache.pkl').read_bytes())
    out={}
    for ds in ('sparc','cosql'):
        records=read(E/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
        S=systems[ds]['S'];R4={};S.set_ctx(records)
        orig={r['did']:r for r in map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open())}
        selected=read(E/'e392_history_factorial'/f'selected_{ds}_independent.json')
        canon=read(E/'e422_observed_exclusion'/f'paired_train_{ds}.json')
        cal=read(E/'e448_cluster_scores'/f'calibration_{ds}.json')
        panel={(r['did'],r['tid']):r for r in read(E/'e454_explicit_relation'/f'paired_{ds}.json')}
        new=E/'e454_explicit_relation'
        extra=pickle.loads((new/f'prepared_{ds}.pkl').read_bytes())
        lookup={}
        for (dataset,raw,gold,db),v in extra.items():
            pkt=v['value'];lookup[db,pkt['sql']]=pkt['executions'].get(pkt['sql']);R4[db,pkt['sql']]=pkt['r4']
        for source in ('panel','mirror'):
            jobs=[];details=[]
            for i,(r,c,chosen,submitted) in enumerate(zip(records,cal,selected,canon)):
                key=r['did'],r['tid'];db=r['db']
                if source=='panel' and key not in panel:continue
                sqls=c['sqls'];flags=c['flags'];old=chosen['slot'];base_sql=submitted['sql'];base_label=c['base']
                for tr in orig[key[0]]['turns'][key[1]]['arms']['independent']['chains']:
                    v=cache[ds,tr['pred_sql'],r['gold'],db]['value']
                    lookup[db,v['sql']]=v['executions'].get(v['sql']);R4[db,v['sql']]=v['r4']
                if source=='panel':
                    a=panel[key]['arms']['compiled'];sqls=a['candidates'];flags=panel[key]['flags']['compiled'];old=a['slot'];base_sql=a['sql'];base_label=panel[key]['labels']['compiled']
                    if (db,sqls[1]) not in lookup:
                        from collections import ChainMap
                        for (ds0,raw,gold,d0),v in cache.items():
                            if ds0==ds and d0==db and v['value']['sql']==sqls[1]:
                                lookup[db,sqls[1]]=v['value']['executions'].get(sqls[1]);break
                def sig(s):
                    v=lookup[db,s];return v['sig'] if v else None
                g=[j for j,s in enumerate(sqls) if sig(s)==sig(sqls[old])] if sig(sqls[old]) is not None else [old]
                for s in sqls:S._E[db,s]=lookup[db,s]
                jobs.append((i,db,sqls,g,old,r.get('ctx')));details.append((r,flags,base_sql,base_label))
            with ProcessPoolExecutor(20) as pool:res=list(pool.map(work,jobs,chunksize=2))
            states={};rows=[];audit=[]
            for job,(choices,diag),(r,flags,base_sql,base_label) in zip(jobs,res,details):
                i,db,sqls,g,old,ctx=job;labels={};slots={}
                for arm,k in choices.items():
                    s,state,_=submit(r['q'],sqls[k],H.parents[2]/'data'/ds/'database'/db/(db+'.sqlite'),states.get(arm) if r['tid'] else None);states[arm]=state
                    if arm=='base':assert s==base_sql
                    labels[arm]=base_label if s==base_sql else trial.labels(('train',ds,db,s,r['gold']))[1]
                    slots[arm]=k+1
                rows.append(dict(db=db,did=r['did'],tid=r['tid'],labels=labels))
                if diag:audit.append(dict(db=db,did=r['did'],tid=r['tid'],slots=slots,flags=flags,diag=diag))
            out[source,ds]={a:{t:comparison(sub,a,'base')['counts'] for t,sub in [('all',rows),('outside',[r for r in rows if r['db']!='insurance_fnol'])]} for a in choices}
            (H/f'audit_{source}_{ds}.json').write_text(json.dumps(audit))
            (H/f'paired_{source}_{ds}.json').write_text(json.dumps(rows))
            (H/'report.json').write_text(json.dumps({':'.join(k):v for k,v in out.items()},indent=2))
            print(source,ds,len(rows),len(audit),flush=True)
if __name__=='__main__':run()
