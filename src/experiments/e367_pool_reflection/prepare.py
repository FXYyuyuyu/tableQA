import collections,hashlib,json,pickle,sqlite3,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path[:0]=[str(R/'src')]
from mtsql.gen.sql_guard import validate_sql

def save(name,value):(H/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def schema(db):
    p=R/f'data/sparc/database/{db}/{db}.sqlite'
    con=sqlite3.connect(f'file:{p}?mode=ro',uri=True)
    try:return '\n'.join(x[0]+';' for x in con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name") if x[0])
    finally:con.close()
def key(q,g):return ' '.join(q.lower().split())+'\x1f'+' '.join(g.lower().split())

def main():
    excluded=set()
    quarantine=json.loads((R/'src/experiments/e361_history_boundary/resource_quarantine.json').read_text())['entries']
    data={ds:pickle.loads((R/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl').read_bytes()) for ds in ['sparc','cosql']}
    lookup={ds:{(str(t['did']),int(t['tid'])):t for t in a['turns']} for ds,a in data.items()}
    for x in quarantine:
        t=lookup[x['dataset']][(str(x['mirrored_dialogue_id']),int(x['turn']))];excluded.add(key(t['q'],t['gold']))
    # Reuse the already reviewed question/gold exclusions across both datasets.
    from mtsql.planning.transition import _dk
    drop=set(json.loads((R/'src/experiments/e364_semantic_beam/demo_drop_union.json').read_text()))
    records=[];counts={};buckets=collections.defaultdict(list)
    for ds,a in data.items():
        count=collections.Counter();previous=collections.defaultdict(list)
        for i,t in enumerate(a['turns']):
            oks=a['OK'][i];wrong=7-sum(oks);winner_ok=bool(a['WOK'][i]);all_wrong=not any(oks)
            signatures=collections.Counter(repr(sig) for sig,ok in zip(a['SG'][i],oks) if not ok and sig is not None)
            eligible=not winner_ok and wrong>=4
            source_ok=key(t['q'],t['gold']) not in excluded and _dk(t['q'],t['gold']) not in drop
            count['turns']+=1;count['winner_wrong']+=not winner_ok;count['all_wrong']+=all_wrong;count['coerror_eligible']+=eligible;count['quarantined_eligible']+=eligible and not source_ok
            rec=dict(dataset=ds,index=i,did=str(t['did']),tid=int(t['tid']),db=t['db'],q=t['q'],gold=t['gold'],sqls=t['sqls'],winner=t['win'],correct=oks,winner_ok=winner_ok,all_wrong=all_wrong,n_wrong=wrong,max_wrong_execution_cluster=max(signatures.values(),default=0),previous_questions=[p['q'] for p in previous[str(t['did'])]],previous_pool=previous[str(t['did'])][-1]['sqls'] if previous[str(t['did'])] else [],resource_allowed=source_ok)
            records.append(rec);previous[str(t['did'])].append(t)
            if eligible and source_ok:buckets[(ds,'all_wrong' if all_wrong else 'answer_present','first' if not t['tid'] else 'follow')].append(rec)
            if winner_ok and source_ok:buckets[(ds,'correct_control','first' if not t['tid'] else 'follow')].append(rec)
        counts[ds]=dict(count)
    selected=[];db_counts=collections.Counter()
    for bucket,values in sorted(buckets.items()):
        target=2 if bucket[1]=='correct_control' else 6;used=set();picked=[]
        for rec in sorted(values,key=lambda x:digest([x['dataset'],x['did'],x['tid']])):
            if rec['db'] in used or db_counts[rec['db']]>=3:continue
            db_path=R/f"data/sparc/database/{rec['db']}/{rec['db']}.sqlite"
            valid=validate_sql(rec['gold'],db_path)
            if not valid.sql:continue
            item=dict(rec,bucket=list(bucket),case_id=digest([rec['dataset'],rec['did'],rec['tid']])[:16],schema=schema(rec['db']))
            picked.append(item);used.add(rec['db']);db_counts[rec['db']]+=1
            if len(picked)==target:break
        assert len(picked)==target,(bucket,len(picked),target)
        selected+=picked
    (H/'census.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records))
    (H/'source_cases.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in selected))
    save('census_summary.json',dict(datasets=counts,pilot_cases=len(selected),pilot_buckets=dict(collections.Counter('/'.join(x['bucket']) for x in selected)),source_databases=len(db_counts),selection='SHA256 order, at most3 cases per database, known resource exclusions, valid reference SQLite'))
    save('prepare_manifest.json',dict(files={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [H/'PREREG.md',H/'prepare.py',H/'source_cases.jsonl',H/'census.jsonl',R/'src/experiments/e364_semantic_beam/demo_drop_union.json']}))
    save('workflow_status.json',dict(state='prepared_waiting_resource_pilot',datasets=counts,pilot_cases=len(selected)))

if __name__=='__main__':main()
