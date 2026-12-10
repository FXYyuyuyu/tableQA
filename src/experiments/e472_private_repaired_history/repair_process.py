"""Inference-only entry point to the historical selector's candidate repair."""
import sys
import json
from pathlib import Path
from contextlib import redirect_stdout
h=Path(__file__).resolve().parent
with redirect_stdout(sys.stderr):
    sys.path.insert(0,str(h.parent/'e350_normalized_history'))
    import evaluate  # same environment flags and repair modules as the training evaluator
    import sel
for line in sys.stdin:
    sql,db=json.loads(line)
    with redirect_stdout(sys.stderr):
        _,(fixed,_)=sel._prep_one((sql,db))
    print(json.dumps(fixed),flush=True)
