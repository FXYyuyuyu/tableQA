#!/usr/bin/env python3
"""Reuse the frozen train engine; all new targets are prelabelled with strict timeout propagation."""
import json,os,pickle,signal,sys,importlib.util
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];os.chdir(R)
sys.path[:0]=[str(R/'src/experiments/e350_normalized_history'),str(R/'src'),str(R)]
sp=importlib.util.spec_from_file_location('e350_eval',R/'src/experiments/e350_normalized_history/evaluate.py');ev=importlib.util.module_from_spec(sp);sp.loader.exec_module(ev)

def main():
    cache_path=H/'work_cache.pkl';cache=pickle.loads(cache_path.read_bytes()) if cache_path.exists() else pickle.loads((R/'src/experiments/e353_entity_count/work_cache.pkl').read_bytes())
    def expire(*_):raise TimeoutError('new target hard180s timeout')
    signal.signal(signal.SIGALRM,expire)
    for c in map(json.loads,(H/'cases.jsonl').read_text().splitlines()):
        job=('train_label',(c['dataset'],c['proposal'],c['gold'],c['db']))
        if job not in cache:
            signal.alarm(180)
            v=ev.target_label(c['dataset'],c['proposal'],c['gold'],c['db']);signal.alarm(0)
            cache[job]=dict(value=dict(normal=v['normal']['ts'],extended=v['extended']['ts']),error=None)
    cache_path.write_bytes(pickle.dumps(cache))
    src=(R/'src/experiments/e347_binary_set/evaluate.py').read_text()
    src=src.replace("for action in ['baseline','filter','repair']:","for action in ['baseline','repair']:")
    src=src.replace("for action in ['repair','filter']:","for action in ['repair']:")
    src=src.replace("'repair' if gates['repair'] else 'filter' if gates['filter'] else None","'repair' if gates['repair'] else None")
    # Signature is a diagnostic here; e352 primary gate must use raw selection.
    src=src.replace("[f'signature_{action}']","[f'raw_{action}']")
    exec(compile(src,str(H/'evaluate.py'),'exec'),globals())
if __name__=='__main__':main()
