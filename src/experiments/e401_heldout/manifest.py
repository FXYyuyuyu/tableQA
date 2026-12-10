import json
from pathlib import Path
OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'e400_first_schema'

def read(path):return json.loads(path.read_text())
def make():
    used=set()
    for ds in ('sparc','cosql'):
        used.update(r['db'] for r in read(OLD/f'panel_{ds}.json'))
    result={}
    for ds in ('sparc','cosql'):
        rows=read(OUT.parent/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
        result[ds]=[dict(did=str(r['did']),db=r['db']) for r in rows if r['tid']==0 and r['db'] not in used]
    return dict(excluded_databases=sorted(used),datasets=result)
def ids(ds,count):
    return [int(r['did']) for r in read(OUT/'manifest.json')['datasets'][ds]]
if __name__=='__main__':
    path=OUT/'manifest.json';data=make()
    if path.exists():assert read(path)==data
    else:path.write_text(json.dumps(data,indent=2))
