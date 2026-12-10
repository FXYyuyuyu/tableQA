from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import time

from sqlglot import exp

OUT = Path(__file__).resolve().parent
EXPS = OUT.parent
sys.path.insert(0, str(EXPS/'e415_paired_scope'))
import trial
from common import tree
from trial import ROOT, SETS, layout, schema, read, write, transcript

PROMPT = ('Answer the final request in SQLite. For an exclusion, identify what is being excluded: '
          'members of an entity population or values of the attributes requested. Use EXCEPT when the '
          'request is for the difference between sets of answer values. Otherwise use the appropriate '
          'row filter or anti-join. Return the SQL only.')


from exclusion_sql import variants


def rows(split,ds):
    if split=='train':
        ref=read(EXPS/'e392_history_factorial'/f'selected_{ds}_independent.json')
        source=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
        assert len(ref)==len(source)
        for r,t in zip(ref,source):
            assert (str(t['did']),t['tid'])==(r['did'],r['tid'])
            yield dict(did=r['did'],tid=r['tid'],db=t['db'],q=t['q'],gold=t['gold'],sql=r['sql'],labels=r['labels'])
    else:
        base=EXPS/'e358_select_fullstack'/f'pred_{ds}_typed_select.sql'
        ref=read(EXPS/'e417_dev_turn_order/evaluation'/f'paired_{ds}.json')
        sqls=[s for s in base.read_text().splitlines() if s.strip()]
        source=read(EXPS/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
        assert len(sqls)==len(ref)==len(source)
        for s,r,t in zip(sqls,ref,source):
            assert (str(t['did']),t['tid'],t['db'])==(r['did'],r['tid'],r['db'])
            a=r['arms']['typed_select']
            yield dict(did=r['did'],tid=r['tid'],db=t['db'],q=t['q'],gold=t['gold'],sql=s,labels=a['final'],support=a['support'])


def witness(ds, db, sql):
    with closing(sqlite3.connect(f'file:{ROOT}/data/{ds}/database/{db}/{db}.sqlite?mode=ro',uri=True)) as con:
        con.text_factory=lambda b:b.decode(errors='replace')
        start=time.monotonic()
        con.set_progress_handler(lambda:int(time.monotonic()-start>5),10000)
        try:
            cur=con.execute(sql)
            records=cur.fetchmany(20001)
        except sqlite3.Error:
            return None
        if not records or len(records)>20000:
            return None
        return len(cur.description),Counter(tuple((type(x).__name__,x) for x in row) for row in records)


def main():
    trial.OUT=OUT
    (OUT/'answers').mkdir(exist_ok=True)
    tasks=[]
    for ds in SETS:
        fks={v['db_id']:layout(v) for v in read(ROOT/'data'/ds/'tables.json')}
        for split in ('train','dev'):
            events=[]
            questions=defaultdict(list)
            for r in rows(split,ds):
                qs=questions[r['did']]
                assert r['tid']==len(qs)
                qs.append(r['q'])
                v=variants(r['sql'])
                if not v:continue
                db=r['db']
                name=f"{split}-{ds}-{r['did']}-{r['tid']}"
                header='SQLite schema:\n'+schema(ds,db)[0]+'\nForeign keys: '+fks[db]+'\n'
                tasks.append((name,PROMPT,header+transcript(qs)))
                events.append(dict(r,variants=v,name=name))
            write(OUT/f'panel_{split}_{ds}.json',events)
            print(split,ds,len(events),flush=True)
    with ThreadPoolExecutor(24) as pool:
        list(pool.map(trial.generate,tasks))


if __name__=='__main__':
    main()
