"""Classify missed in-pool solutions using only completed score artifacts."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e476_evolutionary_chains'))
from policy import execute
root=HERE/(os.environ.get('PANEL_VARIANT') or '.')

def run(ds):
    rows=json.loads((root/f'rows_{ds}_partial24.json').read_text())
    report={}
    for arm in ('roles','own','peer'):
        counter=Counter()
        for r in rows:
            entry=r['arms'][arm]
            if not any(entry['ok']) or entry['label']['ts']:
                continue
            sigs=[execute(ds,r['db'],s)[1] for s in entry['slots']]
            selected=execute(ds,r['db'],entry['chosen'])[1]
            counter['missed']+=1
            if selected is not None and any(ok and sig==selected for ok,sig in zip(entry['ok'],sigs)):
                counter['correct_in_selected_execution_cluster']+=1
            elif selected is not None and sigs.count(selected)>=2:
                counter['wrong_execution_cluster_majority']+=1
            else:
                counter['no_wrong_majority']+=1
            if not any(r['arms']['native_three']['ok']):
                counter['new_coverage_missed']+=1
        report[arm]=counter
    (root/f'audit_{ds}.json').write_text(json.dumps(report,indent=2))
    print(ds,report,flush=True)

if __name__=='__main__':
    for ds in ('sparc','cosql'):
        run(ds)
