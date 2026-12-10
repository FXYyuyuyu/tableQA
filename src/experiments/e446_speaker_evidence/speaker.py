"""Constrain public provenance while preserving the original generator's full transcript."""
import json
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
sys.path.insert(0,str(EXPS/'e442_evidence_delta'))
import study
from evidence import make_delta,Schema,span
gen=study.gen
BASE=study.HERE

def filter_peer(question,facts):
    parts=question.split('|')
    if len(parts)==1:
        return facts
    public=(parts[0],parts[-1]) if len(parts)==3 else ()
    def quoted(s):
        return any(span(p,s) for p in public)
    return [v for v in facts if quoted(v[1]) and (not v[3].startswith('named ') or quoted(v[3][6:]))]

def corrected(schema,q,own,peers,turn):
    d=make_delta(schema,q,own,peers,turn)
    d['peer']=filter_peer(q,d['peer'])
    return d

def main():
    study.make_delta=corrected
    study.ORIGINALS=[*study.ORIGINALS,BASE/'requests']
    study.HERE=HERE
    for f in ('dialogs','requests'):
        (HERE/f).mkdir(exist_ok=True)
    tok=gen.AutoTokenizer.from_pretrained('/data/fxy/models/qwen3-8b',local_files_only=True)
    for ds in gen.RUNS:
        archive={g['did']:g for g in map(json.loads,(EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open())}
        meta={m['db_id']:m for m in gen.read(gen.ROOT/'data'/ds/'tables.json')}
        cfg=gen.RunConfig.from_yaml(str(gen.ROOT/'src/runs'/gen.RUNS[ds]/'config.yaml'))
        prompter=gen.make_prompter(cfg)
        panel=gen.read(BASE/f'panel_mirror_{ds}.json')
        gen.write(HERE/f'panel_mirror_{ds}.json',panel)
        removed=[]
        for d in panel:
            file=f"mirror-{ds}-{d['did']}.json"
            old=gen.read(BASE/'dialogs'/file)
            affected=False
            for r in old:
                peer=r['deltas']['shared']['peer']
                for fact in peer:
                    if fact not in filter_peer(r['q'],peer):
                        removed.append(dict(did=d['did'],tid=r['tid'],q=r['q'],fact=fact))
                        affected=True
            new=old
            if affected:
                db=d['db']
                s=Schema(meta[db],gen.ROOT/'data'/ds/'database'/db/(db+'.sqlite'))
                study.run(d,archive[d['did']],s,ds,cfg,prompter,tok,prefix='corrected')
                new=gen.read(HERE/'dialogs'/f"corrected-{ds}-{d['did']}.json")
            rows=[dict(did=d['did'],db=d['db'],tid=r['tid'],q=r['q'],arms=dict(shared=dict(sql=r['arms']['shared']['sql']),speaker=dict(sql=n['arms']['shared']['sql']))) for r,n in zip(old,new)]
            gen.write(HERE/'dialogs'/file,rows)
        gen.write(HERE/f'withdrawn_{ds}.json',removed)
        print(ds,len(removed),flush=True)

if __name__=='__main__':
    main()
