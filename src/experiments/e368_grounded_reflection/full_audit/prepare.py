import collections,hashlib,importlib.util,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[3]
sys.path[:0]=[str(R/'src'),str(R/'src/experiments/e362_where_provenance')]
from rule import features
spec=importlib.util.spec_from_file_location('pool_sources',R/'src/experiments/e367_pool_reflection/prepare.py');P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P)

def main():
    seen=set()
    for source in [R/'src/experiments/e367_pool_reflection/source_cases.jsonl',H.parent/'source_cases.jsonl']:
        seen.update((x['dataset'],x['did'],x['tid']) for x in map(json.loads,source.read_text().splitlines()))
    selected=[];counts=collections.Counter()
    for x in map(json.loads,(R/'src/experiments/e367_pool_reflection/census.jsonl').read_text().splitlines()):
        if x['winner_ok'] or x['n_wrong']<4 or not x['resource_allowed'] or (x['dataset'],x['did'],x['tid']) in seen:continue
        a,b=features(x['gold'],x['db']),features(x['winner'],x['db'])
        if not a['safe'] or not b['safe']:continue
        attrs=['tables','inner_fk_edges','conditions','group','having','order','limit','offset']
        different=a['root_type']!=b['root_type'] or len(a['scopes'])!=len(b['scopes']) or any(a['scopes'][0][k]!=b['scopes'][0][k] for k in attrs)
        if not different:continue
        if not P.validate_sql(x['gold'],R/f"data/sparc/database/{x['db']}/{x['db']}.sqlite").sql:counts['invalid_reference_sql']+=1;continue
        selected.append(dict(x,case_id=P.digest([x['dataset'],x['did'],x['tid']])[:16],schema=P.schema(x['db']),bucket=[x['dataset'],'all_wrong' if x['all_wrong'] else 'answer_present','first' if not x['tid'] else 'follow']))
    selected.sort(key=lambda x:x['case_id']);(H/'source_cases.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in selected))
    (H/'source_selection.json').write_text(json.dumps(dict(cases=len(selected),counts=dict(counts),datasets=dict(collections.Counter(x['dataset'] for x in selected)),databases=len({x['db'] for x in selected})),indent=2)+'\n')

if __name__=='__main__':main()
