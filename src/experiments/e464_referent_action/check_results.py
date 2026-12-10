"""Recount paired dialogue scores, compiler activity, and overlap across the two interfaces."""
from pathlib import Path
from collections import defaultdict, Counter
import json
H=Path(__file__).resolve().parent
E=H.parent
read=lambda p:json.loads(p.read_text())

def paired(left,right):
    def summarize(pairs):return [sum(a and not b for a,b in pairs),sum(b and not a for a,b in pairs)]
    out={}
    for m in ('em','ex','ts'):
        turns=[]; groups=defaultdict(list)
        for r,b in zip(left,right):
            assert r[:2]==b[:2]
            pair=(r[2][m],b[2][m])
            turns.append(pair);groups[r[0]].append(pair)
        out['QM-'+m]=summarize(turns)
        out['IM-'+m]=summarize([(all(a for a,b in v),all(b for a,b in v)) for v in groups.values()])
    return out

def main():
    extra={}
    for ds in ('sparc','cosql'):
        outputs={}
        for folder in (E/'e462_referent_generation',H,E/'e463_execution_dispute'):
            dataset=read(folder/f'paired_{ds}.json')
            scores={a:[(r['did'],r['tid'],r['labels'][a]) for r in dataset] for a in dataset[0]['labels']}
            for pair,claimed in read(folder/'report.json')[ds]['comparisons'].items():
                a,b=pair.split('-')
                assert paired(scores[a],scores[b])==claimed['counts']
            if 'closed' in scores:outputs[folder.name]=scores['closed']
        counter=Counter()
        for f in (H/'dialogs').glob(f'mirror-{ds}-*.json'):
            for r in read(f):
                arm=r['arms']['closed']
                if arm['offered']:counter[arm['action']]+=1
        diff=paired(outputs[H.name],outputs['e462_referent_generation'])
        extra[ds]=dict(closed_action_counts=counter,action_vs_optional=diff)
    (H/'verification.json').write_text(json.dumps(extra,indent=2)+'\n')
if __name__=='__main__':main()
