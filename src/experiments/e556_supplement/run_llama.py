from pathlib import Path
import json,sys,subprocess,time,fcntl
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'e474_e422_backbones'))
import run_backbone as b
s=b.service
b.HERE=s.OUT=H
port=8018
name='e556_llama'
assert s.ORIGINAL[port]=='e376_gpu1'
assert json.loads((H/'qall_0/verified.json').read_text())==[]
with (H.parent/'e474_e422_backbones/port_8018.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    for _ in range(2):
        assert b.idle(port) and s.served(port)=='Qwen3-8B'
        time.sleep(3)
    try:
        s.stop(s.ORIGINAL[port],port,'Qwen3-8B')
        b.start('llama',port,name)
        for step in range(1,10):
            if step>1:
                stale=json.loads((H/f'qllama_{step-1}/verified.json').read_text())
                for ds in ['sparc','cosql']:
                    if not any(k[0]==ds for k in stale):
                        (H/f'calls_llama_{step}_{ds}.json').write_bytes((H/f'calls_llama_{step-1}_{ds}.json').read_bytes())
            jobs=[subprocess.Popen([sys.executable,'-u',str(H/'public.py'),'llama',ds,str(step)]) for ds in ['sparc','cosql'] if not (H/f'calls_llama_{step}_{ds}.json').exists()]
            assert [p.wait() for p in jobs]==[0]*len(jobs)
            subprocess.run([sys.executable,'-u',str(H/'score.py'),'llama',str(step)],check=True)
            if not json.loads((H/f'qllama_{step}/verified.json').read_text()):
                print('verified',step);break
        else:raise RuntimeError('stale public histories')
    finally:
        print('restoring 8B')
        s.stop(name,port,b.NAMES['llama'])
        s.start('8',port)
        print('restored')
