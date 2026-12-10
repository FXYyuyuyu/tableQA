import collections,hashlib,importlib.util,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path[:0]=[str(R/'src'),str(R/'src/experiments/e362_where_provenance')]
from rule import features
spec=importlib.util.spec_from_file_location('pool_source_prepare',R/'src/experiments/e367_pool_reflection/prepare.py');P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)

def main():
    rows=list(map(json.loads,(R/'src/experiments/e367_pool_reflection/census.jsonl').read_text().splitlines()));seen={(x['dataset'],x['did'],x['tid']) for x in map(json.loads,(R/'src/experiments/e367_pool_reflection/source_cases.jsonl').read_text().splitlines())}
    buckets=collections.defaultdict(list);counts=collections.Counter()
    for x in rows:
        if not x['resource_allowed'] or (x['dataset'],x['did'],x['tid']) in seen:continue
        if x['winner_ok']:
            buckets[(x['dataset'],'correct_control','first' if not x['tid'] else 'follow')].append(x);continue
        if x['n_wrong']<4:continue
        a,b=features(x['gold'],x['db']),features(x['winner'],x['db'])
        if not a['safe'] or not b['safe']:counts['unsupported']+=1;continue
        attrs=['tables','inner_fk_edges','conditions','group','having','order','limit','offset']
        different=a['root_type']!=b['root_type'] or len(a['scopes'])!=len(b['scopes']) or any(a['scopes'][0][k]!=b['scopes'][0][k] for k in attrs)
        counts['non_projection_difference' if different else 'only_projection_or_same']+=1
        if different:buckets[(x['dataset'],'all_wrong' if x['all_wrong'] else 'answer_present','first' if not x['tid'] else 'follow')].append(x)
    selected=[];db_count=collections.Counter()
    for bucket,values in sorted(buckets.items()):
        target=2 if bucket[1]=='correct_control' else 4;picked=[];local=set()
        for x in sorted(values,key=lambda v:P.digest(['grounded-v2',v['dataset'],v['did'],v['tid']])):
            if x['db'] in local or db_count[x['db']]>=3:continue
            if not P.validate_sql(x['gold'],R/f"data/sparc/database/{x['db']}/{x['db']}.sqlite").sql:continue
            picked.append(dict(x,bucket=list(bucket),case_id=P.digest([x['dataset'],x['did'],x['tid']])[:16],schema=P.schema(x['db'])));local.add(x['db']);db_count[x['db']]+=1
            if len(picked)==target:break
        assert len(picked)==target,(bucket,len(picked),target)
        selected+=picked
    (H/'source_cases.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in selected))
    (H/'source_selection.json').write_text(json.dumps(dict(counts=dict(counts),sources=len(selected),databases=len(db_count),buckets=dict(collections.Counter('/'.join(x['bucket']) for x in selected))),indent=2)+'\n')

if __name__=='__main__':main()
