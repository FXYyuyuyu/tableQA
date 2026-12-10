import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e434_field_roles'))
from score_experiments import comparison,prepare,trial
out={}
for ds in ('sparc','cosql'):
    rows=prepare(ds,HERE,'cross');out[ds]=comparison(rows,'dispute','base')
    trial.di.write(HERE/f'paired_{ds}.json',[dict(did=r['did'],tid=r['tid'],db=r['db'],q=r['q'],labels=r['labels'],choices=r['choices']) for r in rows])
trial.di.write(HERE/'report.json',out)
