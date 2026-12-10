import os
import subprocess
import sys
from pathlib import Path
OUT=Path(__file__).resolve().parent
OLD=OUT.parent/'e408_scope_generation'
sys.path.insert(0,str(OLD))
import run_generate as g
g.OUT=OUT
if __name__=='__main__':
    import panel
    os.environ["EXPERIMENT_OUT"]=str(OUT)
    for ds in g.SETS:
        p=OUT/f'manifest_{ds}.json'
        if not p.exists():
            p.symlink_to(OLD/p.name)
    # Use the same selection routine, retaining every eligible turn.
    panel.main(output=OUT, full=True)
    (OUT/'answers').mkdir(exist_ok=True)
    tasks=[]
    for ds in g.SETS:
        keys={tuple(x) for x in g.read(OUT/f'panel_{ds}.json')}
        for r in g.read(OUT/f'manifest_{ds}.json'):
            if (r['did'],r['tid']) not in keys:continue
            for arm in g.ARMS:
                name=f"{ds}-{r['did']}-{r['tid']}-{arm}.json"
                dest=OUT/'answers'/name
                if not dest.exists() and (OLD/'answers'/name).exists():
                    dest.symlink_to(OLD/'answers'/name)
                tasks.append((r,arm))
    with g.concurrent.futures.ThreadPoolExecutor(40) as pool:
        for _ in pool.map(g.execute,tasks): pass
    print('full gate complete',len(tasks),flush=True)
