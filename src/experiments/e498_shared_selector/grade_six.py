"""Isolate the historical metric evaluator and its module search path."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ == '__main__':
    path = Path(sys.argv[1])
    sys.path.insert(0, str(next(path.parent.parent.glob('e434_*'))))
    from score_experiments import score_job

    jobs = list(map(tuple, json.loads(path.read_text())))
    with ProcessPoolExecutor(4) as pool:
        result = list(pool.map(score_job, jobs))
    path.with_suffix('.labels').write_text(json.dumps(result))
