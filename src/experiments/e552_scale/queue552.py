"""Resume from verified passes. Switch idle local vLLM services only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import fcntl, json, subprocess, sys, time
H=Path(__file__).resolve().parent
old=H.parent/'e473_e422_scale'
sys.path.insert(0,str(old))
from run_scale import service as s,idle
s.OUT=H
def run(log,script,*args):
    with (H/(log+'.log')).open('a') as f:
        subprocess.run([sys.executable,'-u',str(H/script),*args],stdout=f,stderr=subprocess.STDOUT,check=True)
def rollout(m,pool):
    for i in range(1,7):
        step=str(i)
        path=H/f'q{m}_{i}'/'verified.json'
        if not path.exists():
            s.status('inference',model=m,step=i)
            list(pool.map(lambda ds:run(f'gen_{m}_{i}_{ds}','public.py',m,ds,step),('sparc','cosql')))
            s.status('scoring',model=m,step=i)
            run(f'eval_{m}_{i}','score.py',m,step)
        if not json.loads(path.read_text()):
            (H/f'final_{m}.txt').write_text(step)
            return
    raise ValueError('inconsistent public prefix')
with (old/'service.lock').open('w') as lock,ThreadPoolExecutor(2) as pool:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert json.loads((H/'qall_0/verified.json').read_text())==[]
    todo=[m for m in ('4','14') if not (H/f'final_{m}.txt').exists()]
    if todo:
        for _ in range(2):
            assert all(s.served(port)=='Qwen3-8B' and idle(port) and s.has(name) for port,name in s.ORIGINAL.items())
            time.sleep(2)
        try:
            for port,name in s.ORIGINAL.items():s.stop(name,port,'Qwen3-8B')
            for m in todo:
                ports=[8017] if m=='14' else list(s.ORIGINAL)
                s.status('loading',model=m)
                list(pool.map(lambda p:s.start(m,p),ports))
                rollout(m,pool)
                for p in ports:s.stop(f'e396_q{m}_{p}',p,f'Qwen3-{m}B')
        finally:
            s.status('restoring_8b')
            for m in todo:
                for p in s.ORIGINAL:s.stop(f'e396_q{m}_{p}',p,f'Qwen3-{m}B')
            list(pool.map(lambda p:s.start('8',p),s.ORIGINAL))
            s.status('8b_restored')
    s.status('complete')
