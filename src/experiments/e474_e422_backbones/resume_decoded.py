"""Use the native tokenizer on generated DeepSeek 6.7B token IDs on both ports."""
from contextlib import ExitStack
import fcntl
import subprocess

import run_backbone as master

HERE=master.HERE
KEY='deepseek'
PORTS={'sparc':8017,'cosql':8018}


def main():
    service=master.service
    env=dict(service.ENV,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    with ExitStack() as stack:
        for port in PORTS.values():
            lock=stack.enter_context((HERE/f'port_{port}.lock').open('w'))
            fcntl.flock(lock,fcntl.LOCK_EX)
            assert service.served(port)==master.NAMES[KEY]
        try:
            for stage, flag in (('smoke_native_decode',['--smoke']),('generation',[])):
                master.write_status(KEY,stage)
                jobs=[]
                with ExitStack() as stage_logs:
                    for ds, port in PORTS.items():
                        log=stage_logs.enter_context((HERE/f'{stage}_{KEY}_{ds}.log').open('a'))
                        cmd=[service.PY,'-u',str(HERE/'generate_backbone.py'),KEY,str(port),'--dataset',ds,*flag]
                        jobs.append((cmd,log,subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)))
                    for cmd, log, child in jobs:
                        for attempt in range(3):
                            status=child.wait()
                            if status==0:
                                break
                            if attempt==2:
                                raise RuntimeError(f'{stage} failed: {log.name}')
                            child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
        finally:
            master.write_status(KEY,'restoring_qwen')
            for ds,port in PORTS.items():
                name='e474_deepseek_service' if ds=='sparc' else 'e474_deepseek_cosql_service'
                service.stop(name,port,master.NAMES[KEY])
            for port in PORTS.values():
                service.start('8',port)
        master.write_status(KEY,'complete')


if __name__=='__main__':
    try:
        main()
    except Exception:
        master.write_status(KEY,'failed')
        raise
