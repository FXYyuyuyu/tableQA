"""Fresh generation on dialogue databases held out from the design panel."""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'e531_reconstructed'
sys.path.insert(0,str(BASE))
import run531 as source

def panel(ds,data):
    used={data[did][0]['db'] for did in json.loads((BASE/f'plan_{ds}.json').read_text())}
    order=lambda s:hashlib.sha256(f'e533/{ds}/{s}'.encode()).digest()
    selected={}
    for did in sorted(data,key=order):
        rows=data[did]
        db=rows[0]['db']
        if db not in used and len(rows)>=3:
            selected.setdefault(db,did)
    return [selected[db] for db in sorted(selected,key=order)[:16]]

if __name__=='__main__':
    source.HERE=HERE/'donors'
    source.panel=panel
    os.environ['E531_PRIVATE_ONLY']='1'
    source.run(sys.argv[1])
