"""Replicate the native e525 pulse on new dialogues from both training mirrors."""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'e525_compact_gap'
dataset = sys.argv[1]
action = sys.argv[2]
assert dataset in ('sparc','cosql')
rank_only = sys.argv[3:] == ['rank']
folder = (HERE/'rank_only'/dataset) if rank_only else HERE/dataset
folder.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(OLD))

if action == 'score':
    from grade_transfer525 import main
    main(dataset,folder)
elif action == 'generate':
    import transfer525 as trial
    gen = trial.gen
    trial.DS = dataset
    trial.HERE = folder
    def plan():
        dialogs = {d['did']:d for d in gen.snapshots(dataset)}
        if rank_only:
            selected = {}
            events = gen.read(HERE/dataset/'rank_full_train.json')
            design = set(gen.read(OLD/'transfer_plan.json')['selected']) if dataset=='cosql' else set()
            design.update(p.stem for p in (HERE.parent/'e527_disagreement_pulse'/'rollouts'/dataset).glob('*.json'))
            for did,event in events.items():
                i = event['tid']
                queries = gen.sqls(gen.chains(dialogs[did]['turns'][i]))
                selected[did] = dict(first=i,donors=[queries[0],queries[5]],panel='previously_tested' if did in design else 'other')
            gen.write(folder/'transfer_plan.json',dict(selected=selected))
            return dialogs,selected
        active = {did:v for did,d in dialogs.items() if (v:=trial.first_gate(d))}
        old = set(gen.read(OLD/'transfer_plan.json')['selected']) if dataset=='cosql' else set()
        old.update(x.stem for x in (HERE.parent/'e527_disagreement_pulse'/'rollouts'/dataset).glob('*.json'))
        eligible = sorted(active.keys()-old,key=lambda did:hashlib.sha256(f'e528/{dataset}/{did}'.encode()).digest())
        selected = {did:dict(first=active[did][0],donors=active[did][1],panel='fresh') for did in eligible[:24]}
        assert len(selected)==24
        record = dict(eligible=len(active),fresh_eligible=len(eligible),selected=selected)
        file = folder/'transfer_plan.json'
        if file.exists():
            assert gen.read(file)==record
        else:
            gen.write(file,record)
        return dialogs,selected
    trial.plan = plan
    trial.run()
else:
    raise ValueError(action)
