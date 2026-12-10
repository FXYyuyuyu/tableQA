"""Test which record membership differs between the two projections on scoring instances."""
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'e434_field_roles'))
from score_experiments import di,trial


def quote(s):
    return '"'+s.replace('"','""')+'"'


def measure(db,prop,base,new,gold):
    child,fk,parent,pk=[quote(prop[k]) for k in ('record_table','record_key','parent_table','parent_key')]
    norm=di.scoring.train_eval.normalize
    with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)) as con:
        def rows(sql):
            return Counter(con.execute(sql))
        null,orphans=con.execute(f'SELECT COUNT(*) FILTER (WHERE c.{fk} IS NULL), COUNT(*) FILTER (WHERE c.{fk} IS NOT NULL AND NOT EXISTS (SELECT 1 FROM {parent} p WHERE p.{pk}=c.{fk})) FROM {child} c').fetchone()
        a,b,ref=[rows(norm(sql)) for sql in (base,new,gold)]
        metadata=con.execute(f'PRAGMA foreign_key_list({child})').fetchall()
        return dict(null_rows=null,orphan_rows=orphans,base_equal=a==ref,proposal_equal=b==ref,
                    extra_rows=sum((b-a).values()),lost_rows=sum((a-b).values()),foreign_keys=metadata)


def main():
    output={}
    for ds in ('sparc','cosql'):
        orig=di.read(HERE.parent/'e433_projection_generation'/f'paired_train_{ds}.json')
        recorded=di.read(HERE/f'expanded_train_{ds}.json')
        cases=[]
        for ref,record in zip(orig,recorded):
            assert (ref['did'],ref['tid'])==(record['did'],record['tid'])
            prop=record.get('proposal')
            if not prop:continue
            db=ref['db']
            options=(prop,ref['pred']['base'],prop['sql'],ref['gold'])
            actual=measure(di.ROOT/'data'/ds/'database'/db/(db+'.sqlite'),*options)
            suite={p.name:measure(p,*options) for p in trial.fixtures(db)}
            assert len(suite)==40
            cases.append(dict(db=db,did=ref['did'],tid=ref['tid'],actual=actual,instances=suite))
        output[ds]=cases
    di.write(HERE/'witness.json',output)


if __name__=='__main__':
    main()
