import sys
import runpy
from pathlib import Path
sys.argv.append('symmetric')
runpy.run_path(str(Path(__file__).with_name('grade.py')),run_name='__main__')
