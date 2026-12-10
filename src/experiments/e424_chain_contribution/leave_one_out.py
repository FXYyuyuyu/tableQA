import os
from pathlib import Path
import shutil
import sys

OUT=Path(__file__).resolve().parent
EXPS=OUT.parent
sys.path.insert(0,str(EXPS/'e408_scope_generation'))
import run_eval as shared

MODES=[f'without_p{i+1}' for i in range(7)]


def views(rows,formal,ds,selector,repair):
    result={'typed_select':(rows,formal)}
    for i,mode in enumerate(MODES):
        result[mode]=tuple([dict(t,cands=[c for c in t['cands'] if c['slot']!=i]) for t in table]
                           for table in (rows,formal))
    return result


if __name__=='__main__':
    dev=shared.dev
    dev.OUTPUT=OUT/'evaluation'
    dev.OUTPUT.mkdir(exist_ok=True)
    dev.ARMS=MODES
    dev.build_tables=views
    os.environ.update(EXPERIMENT_OUT=str(dev.OUTPUT),EXPERIMENT_MODES=','.join(['baseline','typed_select',*MODES]))
    cache=dev.OUTPUT/'work_cache.pkl'
    if not cache.exists():
        shutil.copy2(EXPS/'e417_dev_turn_order/evaluation/work_cache.pkl',cache)
    dev.run()
