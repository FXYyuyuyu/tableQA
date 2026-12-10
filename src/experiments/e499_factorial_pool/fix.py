import json,os,sys
from pathlib import Path
p=Path(sys.argv[1]);sys.path.insert(0,str(next(p.parent.parent.glob('e273_*'))))
import sel
ds=sys.argv[2]
sel.SCH=sel.load_schema(ds);sel.TSUP=sel.train_join_support(ds,sel.SCH)
sel.DBP=lambda db:str(p.parents[3]/'data'/ds/'database'/db/(db+'.sqlite'))
pairs=json.loads(p.read_text())
p.with_suffix('.fixed').write_text(json.dumps([sel._prep_one((s,db))[1][0] for s,db in pairs]))
