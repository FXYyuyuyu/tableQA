from pathlib import Path
import sys
H=Path(__file__).resolve().parent
ds=sys.argv[1];sys.argv[1:]=[ds,'--native']
sys.path.insert(0,str(next(H.parent.glob('e494_*'))))
import importlib.util
spec=importlib.util.spec_from_file_location("paired_native_e494",Path(sys.path[0])/"score.py")
score=importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)
score.H=H
score.run(ds)
