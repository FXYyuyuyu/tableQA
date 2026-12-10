#!/usr/bin/env python3
"""Versioned evaluation-only extension for missing CoSQL train databases.

Never modifies e278's frozen suite or labels. Uses the same generator, 40 seeds,
CoSQL train literals, and explicit CoSQL schema metadata for the extra databases.
"""
import json
import os
import pickle
import sqlite3
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
os.chdir(ROOT)
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'src/experiments/e278_train_testsuite')]
import gen
from mtsql.data.loader import load_dialogues

OUT=HERE/'suite_cosql_extra_v1'


def generate(job):
    db,k,lits=job
    path=OUT/db/f'{db}_g{k}.sqlite'
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        tmp=path.with_suffix('.building')
        if tmp.exists():tmp.unlink()
        con=gen.build(db,lits,f'{db}-{k}-341',str(tmp))
        con.close()
        tmp.replace(path)
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as con:
        integrity=con.execute('PRAGMA integrity_check').fetchone()[0]
        tables=[x[0] for x in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        expected=[t for t,_ in gen._source(db)[0]]
        if set(tables)!=set(expected) or integrity!='ok':raise RuntimeError(f'{db}/{k}: invalid database')
        rows={t:con.execute('SELECT COUNT(*) FROM "'+t.replace('"','""')+'"').fetchone()[0] for t in tables}
        return dict(db=db,copy=k,integrity=integrity,rows=rows)


def main():
    a=pickle.load(open(ROOT/'src/experiments/e340_error_targeted/anat_cosql_train.pkl','rb'))
    dbs=sorted({t['db'] for t in a['turns'] if not list((ROOT/'src/experiments/e278_train_testsuite/suite_train'/t['db']).glob('*.sqlite'))})
    gen.TB.update({t['db_id']:t for t in json.loads((ROOT/'data/cosql/tables.json').read_text())})
    sqls=defaultdict(list)
    for d in load_dialogues('cosql','train'):
        if d['database_id'] in dbs:
            sqls[d['database_id']].extend(t['query'] for t in d['interaction'])
    jobs=[(db,k,gen.sql_literals(sqls[db])) for db in dbs for k in range(40)]
    with ProcessPoolExecutor(8) as pool:results=list(pool.map(generate,jobs,chunksize=5))
    report=dict(version='cosql_extra_v1_seed341',evaluation_only=True,databases=dbs,copies=len(results),
        covered_turns=sum(t['db'] in dbs for t in a['turns']),
        empty_table_instances=sum(n==0 for r in results for n in r['rows'].values()),
        warning='Synthetic coverage is not a proof of equivalence. DDL constraints are retained; generation is identical to e278 and may have empty tables.',
        results=results)
    (HERE/'suite_supplement_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print({k:v for k,v in report.items() if k!='results'})


if __name__=='__main__':main()
