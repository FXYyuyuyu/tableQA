"""Score all three live rollouts with one frozen selector and test suite."""
import shutil
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ds,name=sys.argv[1:3]
sys.argv=sys.argv[:2]
sys.path.insert(0,str(HERE.parent/'e526_specialized_trio'))
import score526

score526.HERE=HERE/name
cache=score526.HERE/'score_cache'
cache.mkdir(exist_ok=True)
for part in ('prepare','labels'):
    file=f'{part}_{ds}.pkl'
    src=HERE.parent/'e531_reconstructed'/'score_cache'/file
    if not (cache/file).exists() and src.exists():
        shutil.copyfile(src,cache/file)
count=len(score526.read(score526.HERE/f'plan_{ds}.json'))
assert len(list((score526.HERE/'rollouts'/ds).glob('*.json')))==count
score526.score(ds,None if name=='full' else count)
