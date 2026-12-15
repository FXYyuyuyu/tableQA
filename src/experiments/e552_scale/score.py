"""Use the e548b selector and guard at each model size, including the six-slot control."""
from pathlib import Path
from functools import lru_cache
import sys,json,shutil,pickle

H=Path(__file__).resolve().parent
E=H.parent
OLD=E/'e548b_public_context'
SCALE=E/'e473_e422_scale'
size,step=sys.argv[1:3]
step=int(step)
sys.path.insert(0,str(E/'e521_official_receiver'))
from score521 import compact_selector,score
from score_dev520 import dev,read
from common479 import groups,execute
base_views=dev.build_tables
sizes=['4','14','8'] if step==0 else [size]
out=H/f'q{size}_{step}'
out.mkdir(exist_ok=True)
arms=['archive']
for model in sizes:
    arms.append('six'+model)
    if step or model=='8':
        arms.append('pub'+model)

# The frozen selector only sees the candidate SQL. Identical pools yield the same submissions.
if step>1:
    last=H/f'q{size}_{step-1}'
    same=True
    for ds in ('sparc','cosql'):
        prev,now=[read(H/f'calls_{size}_{i}_{ds}.json') for i in (step-1,step)]
        assert prev.keys()==now.keys()
        same &= all(prev[k]['witness']['sql']==now[k]['witness']['sql'] for k in now)
        for row in read(last/f'paired_dev_{ds}.json'):
            key=f"{row['did']}.{row['tid']}"
            if key in now:
                assert now[key]['witness']['previous']==prior
            prior=row['sql']['pub'+size]
    if same:
        for ds in ('sparc','cosql'):
            for name in ('paired_dev','report_dev'):
                path=f'{name}_{ds}.json'
                shutil.copy2(last/path,out/path)
        (out/'verified.json').write_text('[]')
        print('All submitted inputs identical to previous selector run')
        sys.exit(0)

def get_pool(ds,rows,model):
    prefix=SCALE/f'q{model}b'
    manifest=read(prefix/f'manifest_{ds}.json')
    assert manifest['model']==f'Qwen3-{model}B' and manifest['parser']=='e363 legacy'
    result=[]
    for row in rows:
        d,t=row['did'],row['tid']
        if not t:
            traces=[read(prefix/ds/f'{d}-{slot}.json') for slot in range(6)]
        sqls=[]
        for slot,chain in enumerate(traces):
            item=chain[t]
            assert (item['dialog_id'],item['turn_id'],item['db_id'],item['question'],item['source_slot'],item['model'])==(d,t,row['db'],row['q'],slot,manifest['model'])
            assert item['history_policy']=='predicted' and len(item['requests'])==1 and 'gold' not in item
            sqls.append(item['pred_sql'] or '')
        result.append(sqls)
    return result

def plan(ds,proxy):
    result={}
    for row in proxy:
        d,t,db=row['did'],row['tid'],row['db']
        if not t or row['q'].strip()=='* I have left the chat *':continue
        sqls=[c['sql'] for c in row['cands'][:6]]
        top=groups(ds,db,sqls,range(6))[:2]
        if len(top)<2 or len(top[1])<2 or len(top[0])-len(top[1])>1:continue
        options=[sqls[group[0]] for group in top]
        if all(execute(ds,db,s)[0]=='ok' for s in options):
            result[f'{d}.{t}']=dict(db=db,options=options,sizes=list(map(len,top)))
    return result

def views(rows,formal,ds,S,r4):
    from uncast import uncast
    result={'typed_select':(rows,formal),'archive':(rows,formal)}
    @lru_cache(None)
    def prep(sql,db):
        rep=S.rep(sql,db)
        core=uncast(r4.get((rep,db),rep))
        _,(proxy,hit)=S._prep_one((sql,db))
        return dict(raw=sql,sql=proxy,r4=hit,slot=6),dict(raw=rep,sql=core,r4=(rep,db) in r4,slot=6)
    if not step:
        raw={m:get_pool(ds,rows,m) for m in ('4','14')}
        dev.frozen_inputs=lambda ds,rows:raw
        prepared=base_views(rows,formal,ds,S,r4)
    for m in sizes:
        path=H/f'private_{m}_{ds}.pkl'
        if step:
            pair=pickle.loads(path.read_bytes())
        elif m=='8':
            pair=tuple([dict(row,cands=row['cands'][:6]) for row in table] for table in (rows,formal))
        else:
            pair=prepared[m]
            path.write_bytes(pickle.dumps(pair))
        result['six'+m]=pair
        if not step:
            sites=plan(ds,pair[0])
            if m=='8':
                ref=read(E/'e546_public_p7'/f'plan_dev_{ds}.json')
                assert sites.keys()==read(OLD/f'calls3_{ds}.json').keys()
                for key,site in sites.items():
                    d,t=key.split('.')
                    assert site['options']==ref[d]['sites'][t]['options']
            (H/f'sites_{m}_{ds}.json').write_text(json.dumps(sites))
            print('sites',m,ds,len(sites),flush=True)
        if 'pub'+m not in arms:continue
        calls=read(OLD/f'calls3_{ds}.json') if m=='8' else read(H/f'calls_{m}_{step}_{ds}.json')
        assert calls.keys()==read(H/f'sites_{m}_{ds}.json').keys()
        public=([],[])
        for i,row in enumerate(rows):
            key=f"{row['did']}.{row['tid']}"
            extra=None
            if key in calls:
                sql=calls[key]['witness']['sql'] or ''
                extra=prep(sql,row['db']) if sql!=row['cands'][6]['raw'] else (row['cands'][6],formal[i]['cands'][6])
            for j,table in enumerate(pair):
                orig=table[i]
                public[j].append(dict(orig,cands=orig['cands']+([extra[j]] if extra else [])))
        result['pub'+m]=public
    return result

def transform(src):
    return compact_selector(src).replace("mode not in ('control','pulse')","mode in ('baseline','typed_select','archive')")

for ds in ['sparc','cosql']:
    (H/f'plan_dev_{ds}.json').write_text('{}')
if not (out/'work_cache.pkl').exists():
    if not step:
        work=pickle.loads((SCALE/'evaluation/work_cache.pkl').read_bytes())
        work.update(pickle.loads((OLD/'eval3/work_cache.pkl').read_bytes()))
        (out/'work_cache.pkl').write_bytes(pickle.dumps(work))
    else:
        prev=H/f'q{size}_{step-1}' if step>1 else H/'qall_0'
        shutil.copy2(prev/'work_cache.pkl',out/'work_cache.pkl')
score(out,candidate_views=views,arms=arms,branch_dir=H,reference='full',evaluator_transform=transform)
bad=[]
for ds in ['sparc','cosql']:
    records=read(out/f'paired_dev_{ds}.json')
    ref=read((H/'qall_0' if step else OLD/'eval3')/f'paired_dev_{ds}.json')
    if not step:
        previous_scale=read(SCALE/'evaluation'/f'paired_{ds}.json')
        for row,a,old in zip(records,ref,previous_scale):
            for field in ('sql','labels','coverage'):
                for name,prev in [('six8','six'),('pub8','witness')]:
                    assert row[field][name]==a[field][prev],(ds,row['did'],row['tid'],name,field)
            for m in ('4','14'):
                assert row['coverage']['six'+m]==old['arms'][f'q{m}b']['slots'][:6]
    else:
        calls=read(H/f'calls_{size}_{step}_{ds}.json')
        for row,a in zip(records,ref):
            assert row['sql']['six'+size]==a['sql']['six'+size]
            d,t=row['did'],row['tid']
            key=f'{d}.{t}'
            if key in calls and calls[key]['witness']['previous']!=prior:
                bad.append((ds,key))
            prior=row['sql']['pub'+size]
print('stale',bad)
(out/'verified.json').write_text(json.dumps(bad))
