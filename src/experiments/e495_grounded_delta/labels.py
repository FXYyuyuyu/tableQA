from pathlib import Path
import json,sys
from concurrent.futures import ProcessPoolExecutor
p=Path(sys.argv[1]);sys.path.insert(0,str(next(p.parent.parent.glob('e434_*'))))
from score_experiments import score_job
jobs=list(map(tuple,json.loads(p.read_text())))
with ProcessPoolExecutor(4) as pool:
    out=[(k,r['ts']) for k,r in pool.map(score_job,jobs)]
p.with_suffix('.labels').write_text(json.dumps(out))
