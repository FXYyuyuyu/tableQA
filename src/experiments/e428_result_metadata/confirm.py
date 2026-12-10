from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
PILOT = OUT.parent / 'e427_previous_result'
sys.path.insert(0, str(PILOT))
from generate import SETS, read, run

if __name__ == '__main__':
    excluded = {d['db'] for ds in SETS for d in read(PILOT / f'panel_{ds}.json')}
    run(folder=OUT, arms=('plain', 'feedback', 'metadata'), salt='e428',
        excluded_dbs=excluded, require_suite=True, intro='Observed result of that prediction:')
