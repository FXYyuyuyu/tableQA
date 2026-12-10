"""Verify train identities and resource boundaries without evaluating new SQL."""
import collections,hashlib,json
from pathlib import Path
import yaml
from mtsql.data.loader import load_dialogues
H=Path(__file__).resolve().parent;R=H.parents[2]

def main():
    census=list(map(json.loads,(R/'src/experiments/e367_pool_reflection/census.jsonl').read_text().splitlines()))
    report={'new_candidate_performance_inspected':False,'datasets':{},'checks':{}}
    configs={}
    for ds in ['sparc','cosql']:
        cfg=yaml.safe_load((H/f'cfg_{ds}.yaml').read_text());configs[ds]=cfg
        original=load_dialogues(ds,'train');ids=json.loads((R/cfg['dialog_ids']).read_text());dialogs=[original[i] for i in ids]
        rows=[x for x in census if x['dataset']==ds];safe=list(map(json.loads,(H/f'pool_input_{ds}.jsonl').read_text().splitlines()))
        assert len(rows)==sum(len(x['interaction']) for x in dialogs)==len(safe)
        for x,y in zip(rows,safe):
            d=dialogs[int(x['did'])];t=d['interaction'][x['tid']]
            assert x['db']==d['database_id'] and x['q']==t['utterance'] and x['gold']==t['query']
            assert set(y)=={'did','tid','db','q','sqls'} and y=={k:x[k] for k in y}
        report['datasets'][ds]={'dialogues':len(dialogs),'turns':len(rows),'identity_mismatches':0,'target_gold_in_teacher':False}
    allowed={'dataset','run_name','dialog_ids','base_url'}
    assert {k:v for k,v in configs['sparc'].items() if k not in allowed}=={k:v for k,v in configs['cosql'].items() if k not in allowed}
    banks={kind:list(map(json.loads,(H/f'bank_{kind}.jsonl').read_text().splitlines())) for kind in ['positive','single','pool']}
    support=json.loads((R/'src/experiments/e368_grounded_reflection/source_vetted/source_support.json').read_text())
    ids=[x['case_id'] for x in banks['positive']]
    assert len(ids)==len(set(ids))==18 and set(ids)==set(support['proofs'])
    for b in banks.values():
        assert [x['case_id'] for x in b]==ids
        assert all(not any(k in x for k in ['lesson','cause','mistake']) for x in b)
    manifest=json.loads((H/'bank_manifest.json').read_text())
    assert all(hashlib.sha256((H/name).read_bytes()).hexdigest()==digest for name,digest in manifest['files'].items())
    report['checks'].update(configs_equal=True,same_resource_sources=True,source_support_complete=True,resource_hashes_valid=True,model_generated_causes_included=False)
    report['resource_cases']=len(ids);report['source_databases']=len({x['db'] for x in banks['pool']})
    report['families']=dict(collections.Counter(x['source_family'] for x in banks['pool']))
    (H/'input_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':main()
