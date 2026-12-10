"""Switch both idle services, complete e422 model-scale rollouts, and restore 8B."""
from contextlib import ExitStack
import fcntl
from pathlib import Path
import os
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e396_dev_history'))
import scale_queue as service

service.OUT = HERE
SIZES = ('4', '14')
DATASETS = ('sparc', 'cosql')
TURN_COUNTS = {'sparc': 422, 'cosql': 293}


def idle(port):
    with service.LOCAL_HTTP.open(f'http://127.0.0.1:{port}/metrics', timeout=5) as response:
        content = response.read().decode()
    for key in ('running', 'waiting'):
        values = re.findall(r'^vllm:num_requests_' + key + r'(?:\{[^}]*\})?\s+([\d.]+)$', content, flags=re.M)
        if not values or any(float(v) for v in values):
            return False
    return True


def complete(size, ds):
    return len(list((HERE / f'q{size}b' / ds).glob('*.json'))) == 7 * TURN_COUNTS[ds]


def launch(size):
    with ExitStack() as stack:
        children = []
        try:
            for ds in DATASETS:
                if complete(size, ds):
                    continue
                log = stack.enter_context((HERE / f'generate_{size}_{ds}.log').open('a'))
                env = dict(service.ENV, E473_WORKERS='28', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
                command = [service.PY, '-u', str(HERE / 'generate.py'), size, ds, '--online']
                children.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env))
            results = [p.wait() for p in children]
            if any(results) or not all(complete(size, ds) for ds in DATASETS):
                raise RuntimeError(f'{size}B incomplete: {results}')
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                child.wait()


def main():
    with (HERE / 'service.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not all(complete(size, ds) for size in SIZES for ds in DATASETS):
            for port in service.ORIGINAL:
                assert service.served(port) == 'Qwen3-8B' and idle(port), f'{port} must have idle 8B'
            try:
                for port, name in service.ORIGINAL.items():
                    service.stop(name, port, 'Qwen3-8B')
                for size in SIZES:
                    if all(complete(size, ds) for ds in DATASETS):
                        continue
                    ports = (8017,) if size == '14' else (8017, 8018)
                    service.status('starting_service', size=size)
                    for port in ports:
                        service.start(size, port)
                    service.status('generation', size=size)
                    launch(size)
                    for port in ports:
                        service.stop(f'e396_q{size}_{port}', port, f'Qwen3-{size}B')
            finally:
                service.status('restoring_8b')
                for size in SIZES:
                    for port in service.ORIGINAL:
                        service.stop(f'e396_q{size}_{port}', port, f'Qwen3-{size}B')
                for port in service.ORIGINAL:
                    service.start('8', port)
                service.status('8b_restored')
        service.status('evaluating')
        for script in ('evaluate_scale', 'report', 'update_paper'):
            with (HERE / f'{script}.log').open('a') as log:
                subprocess.run([service.PY, '-u', str(HERE / (script+'.py'))],
                               env=dict(service.ENV, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'),
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        service.status('complete')


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        service.status('failed', error=repr(error))
        raise
