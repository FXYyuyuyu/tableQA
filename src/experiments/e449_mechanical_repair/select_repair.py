from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e437_sort_contract'))
from select_pool import main
if __name__=='__main__':
    for arm in ('typo','group','combined'):main(HERE/arm)
