from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e526_specialized_trio'))
import score526
score526.HERE=HERE/'donors'
score526.score(score526.DATASET,16)
