"""Launch only an explicitly reviewed, hash-locked paired resource trial."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
import yaml
H=Path(__file__).resolve().parent;R=H.parents[2]

def main():
    manifest=json.loads((H/'bank_manifest.json').read_text());assert manifest['approved']
    review=H/'resource_review.json';assert hashlib.sha256(review.read_bytes()).hexdigest()==manifest['review_sha256']
    for name,value in manifest['files'].items():assert hashlib.sha256((H/name).read_bytes()).hexdigest()==value
    for relative in manifest['wait_for']:
        while True:
            p=R/relative
            state=json.loads(p.read_text()).get('state') if p.exists() else None
            if state=='pilot_complete_waiting_review':break
            if state=='pilot_failed':raise RuntimeError('Resource analysis failed; inspect before sharing GPUs')
            time.sleep(15)
    configs={}
    for ds in ['sparc','cosql']:
        cfg=yaml.safe_load((R/f'src/experiments/e364_semantic_beam/cfg_{ds}.yaml').read_text());cfg.update(run_name=f'e370_{ds}',max_tokens=6000,n_workers=8,lesson_bank=str((H/'base_bank_reviewed.jsonl').relative_to(R)),demo_drop=str((H/'demo_drop_union.json').relative_to(R)));configs[ds]=cfg
        (H/f'cfg_{ds}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
        rows=[x for x in map(json.loads,(R/'src/experiments/e367_pool_reflection/census.jsonl').read_text().splitlines()) if x['dataset']==ds]
        (H/f'pool_input_{ds}.jsonl').write_text(''.join(json.dumps({k:x[k] for k in ['did','tid','db','q','sqls']},ensure_ascii=False)+'\n' for x in rows))
    allowed={'dataset','run_name','dialog_ids','base_url'};assert {k:v for k,v in configs['sparc'].items() if k not in allowed}=={k:v for k,v in configs['cosql'].items() if k not in allowed}
    shared=[R/p for p in ['src/experiments/e350_normalized_history/evaluate.py','src/experiments/e350_normalized_history/bounded_match.py','src/experiments/e364_semantic_beam/stream_transport.py','src/experiments/e364_semantic_beam/result_identity.py','src/mtsql/gen/parser.py','src/mtsql/gen/sql_guard.py','src/mtsql/gen/structured.py','src/mtsql/pipeline/runner.py','src/mtsql/planning/transition.py']]
    assert all(p.exists() for p in shared)
    paths=shared+list(H.glob('*.py'))+[H/'PREREG.md',H/'bank_manifest.json',review,H/'bank_single.jsonl',H/'bank_pool.jsonl']+[H/f'{stem}_{ds}{ext}' for ds in ['sparc','cosql'] for stem,ext in [('cfg','.yaml'),('pool_input','.jsonl')]]
    (H/'train_setup_manifest.json').write_text(json.dumps(dict(configs_equal=True,allowed_input_differences=sorted(allowed),files={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}),indent=2)+'\n')
    python=str(Path(sys.executable));env='PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 '
    for tag,script,args in [('s','generate.py','sparc'),('c','generate.py','cosql'),('labels','evaluate.py',''),('finish','finish.py','')]:
        cmd=f'cd {R} && {env}{python} -u {H/script} {args} > {H/(tag+"_train.log")} 2>&1'
        subprocess.run(['tmux','new-session','-d','-s','e370_'+tag,cmd],check=True)

if __name__=='__main__':main()
