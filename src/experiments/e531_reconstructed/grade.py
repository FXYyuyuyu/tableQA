"""Score the complete pilot against native reference submissions on the same dialogues."""
from pathlib import Path
import os
import shutil
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e526_specialized_trio'))
import score526 as scorer

scorer.HERE=HERE/'dispatch' if os.getenv('FALLBACK_EDIT')=='1' else HERE/'axes' if os.getenv('AXIS_WITNESS')=='1' else HERE
if scorer.HERE!=HERE and not (scorer.HERE/'requests').exists():
    try:
        (scorer.HERE/'requests').symlink_to('../requests',target_is_directory=True)
    except FileExistsError:
        pass
if scorer.HERE!=HERE:
    base_cache=HERE/"score_cache"
    output=scorer.HERE/"score_cache"
    output.mkdir(exist_ok=True)
    for entry in ("labels","prepare"):
        name=f"{entry}_{scorer.DATASET}.pkl"
        src,dst=base_cache/name,output/name
        if src.exists() and not dst.exists():
            shutil.copyfile(src,dst)
scorer.score(scorer.DATASET,24)
