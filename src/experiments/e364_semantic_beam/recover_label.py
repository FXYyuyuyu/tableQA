"""Retry computational unknowns without scoring them as incorrect answers."""
import faulthandler,json,os,pickle,sys,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path[:0]=[str(R),str(R/'src'),str(R/'src/experiments/e350_normalized_history')]
import evaluate as E
from result_identity import install
install()

def retry(job):
    faulthandler.dump_traceback_later(40,repeat=True)
    started=time.monotonic()
    original=E.execute
    def traced_execute(sql,path,typed=True):
        print('EXECUTION_START',str(path),flush=True)
        value=original(sql,path,typed)
        print('EXECUTION_END',str(path),flush=True)
        return value
    E.execute=traced_execute
    target=E.target_label
    def traced_label(*args):
        print('LABEL_START',flush=True)
        value=target(*args)
        print('LABEL_END',flush=True)
        return value
    E.target_label=traced_label
    try:
        print('RETRY_START',job[0],job[3],flush=True)
        value=E.job_worker(job)
        print('RETRY_FINISH',round(time.monotonic()-started,2),'error',value[1]['error'],flush=True)
        return value
    finally:faulthandler.cancel_dump_traceback_later()

if __name__=='__main__':
    p=H/'candidate_cache.pkl';cache=pickle.loads(p.read_bytes())
    jobs=[k for k,v in cache.items() if v.get('error')]
    with ProcessPoolExecutor(1,initializer=E.B.init_worker) as pool:
        for key,value in pool.map(retry,jobs):
            cache[key]=value;E.save_cache(p,cache)
    errors=[v['error'] for v in cache.values() if v.get('error')]
    (H/'label_recovery_status.json').write_text(json.dumps(dict(state='failed' if errors else 'complete',retried=len(jobs),unknowns=len(errors),errors=errors),indent=2)+'\n')
