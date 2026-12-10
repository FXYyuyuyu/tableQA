"""Detect incompatible TS outcomes for the same first question, DB, and submitted SQL."""
import json
from pathlib import Path
from collections import defaultdict
OUT=Path(__file__).resolve().parent
results={}
for ds in ('sparc','cosql'):
    root=OUT.parent
    rows=json.loads((root/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json').read_text())
    labels=json.loads((root/'e396_dev_history/history'/f'paired_{ds}.json').read_text())
    sqls=[line for line in (root/'e358_select_fullstack'/f'pred_{ds}_typed_select.sql').read_text().splitlines() if line.strip()]
    assert len(rows)==len(labels)==len(sqls)
    groups=defaultdict(list)
    for t,r,sql in zip(rows,labels,sqls):
        assert (t['did'],t['tid'],t['db'])==(r['did'],r['tid'],r['db'])
        if t['tid']==0:
            groups[t['db'],t['q'],sql].append(dict(did=t['did'],gold=t['gold'],ts=r['arms']['typed_select']['final']['ts']))
    results[ds]=[dict(db=db,q=q,pred=sql,items=items) for (db,q,sql),items in groups.items() if len({d['ts'] for d in items})>1]
(OUT/'first_conflicts.json').write_text(json.dumps(results,indent=2))
for ds,rows in results.items():
 print(ds,len(rows),sum(len(x['items']) for x in rows))
 if rows:print(rows[0])
