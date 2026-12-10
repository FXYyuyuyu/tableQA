"""Run one model on its own GPU and restore the original service on that port."""
from pathlib import Path
import fcntl
import os
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
sys.path[:0] = [str(EXPS / 'e473_e422_scale'),str(EXPS / 'e396_dev_history')]
from run_scale import idle
import scale_queue as service
from download import MODELS, MODEL_ROOT

service.OUT = HERE
NAMES = {'llama_sc7':'Meta-Llama-3.1-8B-Instruct', 'oss':'gpt-oss-20b', 'r1':'DeepSeek-R1-Distill-Llama-8B', 'deepseek7':'DeepSeek-Coder-7B-Instruct-v1.5', 'deepseek':'DeepSeek-Coder-6.7B-Instruct', 'llama':'Meta-Llama-3.1-8B-Instruct'}


def start(key,port,name):
    path = MODEL_ROOT / MODELS[key][1]
    assert (path/'e474_snapshot.json').exists()
    context = '4096' if key=='deepseek7' else '16384'
    command = ['env','VLLM_BATCH_INVARIANT=1','FLASHINFER_DISABLE_VERSION_CHECK=1',
           'CUDA_HOME=/data/vllm/venv/lib/python3.12/site-packages/nvidia/cu13',
           'CUDA_VISIBLE_DEVICES='+str(port-8017),service.VLLM,'serve',str(path),
           '--served-model-name',NAMES[key],'--host','127.0.0.1','--port',str(port),
           '--gpu-memory-utilization','0.90','--max-model-len',context,'--enable-prefix-caching',
           '--dtype','bfloat16','--max-num-seqs','56']
    if key == 'oss':
        command.remove('VLLM_BATCH_INVARIANT=1')
        command.extend(['--moe-backend','marlin'])
    if key == 'r1':
        command.extend(['--reasoning-parser','deepseek_r1'])
    log = HERE / f'service_{key}.log'
    subprocess.run(['tmux','new-session','-d','-s',name,
                    'exec '+shlex.join(command)+' >> '+shlex.quote(str(log))+' 2>&1'],check=True)
    for _ in range(240):
        if service.served(port)==NAMES[key]:
            return
        if not service.has(name):
            break
        time.sleep(5)
    raise RuntimeError(f'model failed to start, see {log}')


def write_status(key, stage):
    status = HERE / f'status_{key}.txt'
    temp = status.with_suffix('.tmp')
    temp.write_text(stage+'\n')
    temp.replace(status)
    print(stage,flush=True)


def main(key,port):
    snapshot = MODEL_ROOT / MODELS[key][1] / 'e474_snapshot.json'
    write_status(key,'waiting_for_verified_weights')
    while not snapshot.exists():
        if not (service.has('e474_'+key+'_download') or service.has('e474_weights') or service.has('e474_hub')):
            raise RuntimeError(f'download failed for {key}')
        time.sleep(10)
    with (HERE/f'port_{port}.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(key,port)


def run(key,port):
    name = f'e474_{key}_service'
    original = service.ORIGINAL[port]
    counts = {'sparc':422*7,'cosql':293*7}
    if all(len(list((HERE/key/ds).glob('*.json')))==n for ds,n in counts.items()):
        write_status(key,'complete')
        return
    for _ in range(120):
        if service.served(port)=='Qwen3-8B' and idle(port):
            break
        time.sleep(5)
    else:
        raise RuntimeError(f'{port} must have an idle 8B service before switching')
    try:
        service.stop(original,port,'Qwen3-8B')
        write_status(key,'starting')
        start(key,port,name)
        command = [service.PY,'-u',str(HERE/'generate_backbone.py'),key,str(port)]
        env = dict(service.ENV,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        for stage,extras in [('smoke',['--smoke']),('generation',[])]:
            write_status(key,stage)
            with (HERE/f'{stage}_{key}.log').open('a') as log:
                for attempt in range(3):
                    p = subprocess.run([*command,*extras],env=env,stdout=log,stderr=subprocess.STDOUT)
                    if p.returncode==0:
                        break
                else:
                    raise RuntimeError(f'{key}: {stage} failed, see {log.name}')
        assert all(len(list((HERE/key/ds).glob('*.json')))==n for ds,n in counts.items())
    finally:
        write_status(key,'restoring_qwen')
        service.stop(name,port,NAMES[key])
        service.start('8',port)
    write_status(key,'complete')


if __name__=='__main__':
    key = sys.argv[1]
    try:
        main(key,int(sys.argv[2]))
    except Exception:
        write_status(key,'failed')
        raise
