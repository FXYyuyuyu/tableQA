"""Assign the 4K diagnostic CoSQL partition to the otherwise idle second GPU."""
import fcntl
import subprocess
import sys

import run_backbone as master

HERE=master.HERE


def main(key):
    with (HERE/'port_8018.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        port=8018
        service=master.service
        name=f'e474_{key}_cosql_service'
        assert service.served(port)=='Qwen3-8B' and master.idle(port)
        try:
            service.stop(service.ORIGINAL[port],port,'Qwen3-8B')
            master.start(key,port,name)
            env=dict(service.ENV,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
            command=[service.PY,'-u',str(HERE/'generate_backbone.py'),key,str(port),'--dataset','cosql']
            for attempt in range(3):
                if subprocess.run(command,env=env).returncode==0:
                    return
            raise RuntimeError('secondary CoSQL run did not finish')
        finally:
            service.stop(name,port,master.NAMES[key])
            service.start('8',port)


if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else 'deepseek7')
