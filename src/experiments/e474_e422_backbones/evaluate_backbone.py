"""Select from seven candidates and from the same model's fixed P1 slot."""
from pathlib import Path
import os
import shutil
import sys
import json

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
KEY=sys.argv[1]
SMOKE="--smoke" in sys.argv
NAMES={'llama_sc7':'Meta-Llama-3.1-8B-Instruct', 'oss':'gpt-oss-20b', 'r1':'DeepSeek-R1-Distill-Llama-8B', 'deepseek':'DeepSeek-Coder-6.7B-Instruct',
       'deepseek7':'DeepSeek-Coder-7B-Instruct-v1.5',
       'llama':'Meta-Llama-3.1-8B-Instruct'}
assert KEY in NAMES
sys.path.insert(0,str(EXPS/'e396_dev_history'))
sys.argv=[sys.argv[0],'scale']
import evaluate as frozen
import wta_recovery


def read(path):
    return json.loads(path.read_text())


def backbone_inputs(ds, rows):
    base=HERE/("smoke" if SMOKE else "")/KEY
    manifest=read(base/f'manifest_{ds}.json')
    assert manifest['model']==NAMES[KEY] and manifest['parser']=='e363 legacy'
    if SMOKE:
        from collections import Counter
        assert Counter(p.stem.split('-')[0] for p in (base/ds).glob('*.json'))=={'0':7,'7':7,'13':7}
    did=None
    arm=[]
    for row in rows:
        if SMOKE and row['did'] not in ('0','7','13'):
            # The historical evaluator keys perturbations by original absolute index.
            # These reference rows retain that indexing and are not included in smoke scores.
            arm.append([c['raw'] for c in row['cands']])
            continue
        if row['did']!=did:
            did=row['did']
            traces=[read(base/ds/f'{did}-{k}.json') for k in range(7)]
            assert len({len(chain) for chain in traces})==1
        tid=row['tid']
        pool=[]
        for k,chain in enumerate(traces):
            t=chain[tid]
            assert (t['dialog_id'],t['turn_id'],t['db_id'],t['question'],t['source_slot'],t['model'])==(
                did,tid,row['db'],row['q'],k,NAMES[KEY])
            assert 'gold' not in t
            pool.append(t['pred_sql'])
        arm.append(pool)
    return {KEY:arm, KEY+'_p1':[pool[:1] for pool in arm]}


def main():
    output=HERE / ('evaluation_' + KEY + ('_smoke' if SMOKE else ''))
    output.mkdir(exist_ok=True,parents=True)
    status=output/'status.json'
    if status.exists() and read(status)['state']=='complete':
        return
    frozen.ARMS=[KEY,KEY+'_p1']
    frozen.OUTPUT=output
    frozen.frozen_inputs=backbone_inputs
    os.environ.update(EXPERIMENT_OUT=str(output),EXPERIMENT_MODES=','.join(['baseline','typed_select',*frozen.ARMS]))
    cache=output/'work_cache.pkl'
    if not cache.exists():
        shutil.copy2(EXPS/'e473_e422_scale/evaluation/work_cache.pkl',cache)
    wta_recovery.recover_cache(cache)
    wta_recovery.install()
    frozen.run(execution_sql=wta_recovery.execute_sql)


if __name__=='__main__':
    main()
