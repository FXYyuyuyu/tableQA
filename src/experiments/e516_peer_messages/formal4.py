"""Use the original independent benchmark pool for the fixed e498 miss denominator."""
import os,shutil
from official import HERE,dev,subset
def views(rows,formal,ds,S,r4):
    ks=subset(ds)[0]
    return dict(typed_select=(rows,formal),full4=tuple([dict(r,cands=[c for c in r['cands'] if c['slot'] in ks]) for r in table] for table in (rows,formal)))
if __name__=='__main__':
    dev.build_tables=views;dev.ARMS=['full4'];dev.OUTPUT=HERE/'miss_eval';dev.OUTPUT.mkdir(exist_ok=True)
    os.environ.update(EXPERIMENT_OUT=str(dev.OUTPUT),EXPERIMENT_MODES='baseline,typed_select,full4')
    if not (dev.OUTPUT/'work_cache.pkl').exists():shutil.copy2(HERE/'evaluation/work_cache.pkl',dev.OUTPUT/'work_cache.pkl')
    dev.run()
