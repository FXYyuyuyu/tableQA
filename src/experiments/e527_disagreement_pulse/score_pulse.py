"""Reuse the unchanged selector, reference labels, and suite of e526."""
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'e526_specialized_trio'
ds = sys.argv[1]
sys.path.insert(0,str(BASE))
import score526 as scorer

for path in (BASE/'requests'/ds).glob('*.json'):
    target = HERE/'requests'/ds/path.name
    if not target.exists():
        os.link(path,target)
folder = HERE/'score_cache'
folder.mkdir(exist_ok=True)
for key in ('prepare','labels'):
    path = BASE/'score_cache'/f'{key}_{ds}.pkl'
    if not (folder/path.name).exists():
        shutil.copyfile(path,folder/path.name)
scorer.HERE = HERE
count = len({x['did'] for x in scorer.read(BASE/f'disagreement_{ds}.json')['hits']})
scorer.score(ds,count)
