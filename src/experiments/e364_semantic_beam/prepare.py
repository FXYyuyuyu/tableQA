import hashlib,json
from pathlib import Path
import yaml
H=Path(__file__).resolve().parent;R=H.parents[2]

def main():
    from mtsql.planning.transition import _dk
    dropped=set()
    for ds in ['sparc','cosql']:
        dropped.update(json.loads((R/f'src/experiments/e340_error_targeted/drop_clean_{ds}.json').read_text()))
    quarantine=json.loads((R/'src/experiments/e361_history_boundary/resource_quarantine.json').read_text())['entries']
    import pickle
    mirrored={ds:{(str(t['did']),int(t['tid'])):t for t in pickle.load(open(R/f'src/experiments/e340_error_targeted/anat_{ds}_train.pkl','rb'))['turns']} for ds in ['sparc','cosql']}
    for x in quarantine:
        t=mirrored[x['dataset']][(str(x['mirrored_dialogue_id']),int(x['turn']))]
        dropped.add(_dk(t['q'],t['gold']))
    (H/'demo_drop_union.json').write_text(json.dumps(sorted(dropped),ensure_ascii=False)+'\n')
    bank=[]
    for line in (R/'src/experiments/e340_error_targeted/bank_clean.jsonl').read_text().splitlines():
        x=json.loads(line)
        if _dk(x['q'],x['gold']) not in dropped and not x.get('noise','').lower().startswith('yes'):bank.append(x)
    (H/'bank_reviewed.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in bank))
    configs={}
    for ds in ['sparc','cosql']:
        cfg=yaml.safe_load((R/f'src/experiments/e350_normalized_history/cfg_{ds}.yaml').read_text())
        cfg.update(run_name=f'e364_{ds}',max_tokens=6000,lesson_bank=str((H/'bank_reviewed.jsonl').relative_to(R)),demo_drop=str((H/'demo_drop_union.json').relative_to(R)))
        (H/f'cfg_{ds}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True));configs[ds]=cfg
    allowed=['run_name','dataset','base_url','dialog_ids']
    assert {k:v for k,v in configs['sparc'].items() if k not in allowed}=={k:v for k,v in configs['cosql'].items() if k not in allowed}
    (H/'preparation.json').write_text(json.dumps(dict(same_method_parameters=True,allowed_input_differences=allowed,bank_entries=len(bank),drop_keys=len(dropped),resources_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [H/'bank_reviewed.jsonl',H/'demo_drop_union.json']}),indent=2)+'\n')

if __name__=='__main__':main()
