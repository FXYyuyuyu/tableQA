"""Score completed panels sequentially with one reused selector and label pool."""
import time
from e477_common import DATASETS, HERE, panel
from score_trial477 import score

def ready(ds,mode):
    if mode=='c':
        return True
    folder=HERE/('cross_dialogs' if mode.startswith('cross') else mode+'_dialogs')
    ids=set(panel(ds))
    if mode=='cross_full':
        from e477_common import read
        routes=read(HERE/f'train_routes_{ds}.json')
        ids|={k.split(':')[0] for k,v in routes.items() if any(x['op']=='component' for x in v.values())}
    return all((folder/f'{ds}-{i}.json').is_file() for i in ids)

def main():
    pending=[(ds,mode) for mode in ('probe','guided','native_b','cross','cross_full') for ds in DATASETS]
    errors=[]
    while pending:
        progressed=False
        for ds,mode in list(pending):
            if ready(ds,mode):
                pending.remove((ds,mode))
                progressed=True
                try:
                    score(ds,mode)
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    errors.append((ds,mode,str(exc)))
        if not progressed:
            time.sleep(20)
    if errors:
        raise RuntimeError(errors)

if __name__=='__main__':
    main()
