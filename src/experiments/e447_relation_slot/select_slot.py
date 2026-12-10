import os
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
os.environ['ROWSET_EXPERIMENT_OUT']=str(HERE)
sys.path.insert(0,str(HERE.parent/'e438_rowset_generation'))
from select_pool import main
if __name__=='__main__':main(slot=1)
