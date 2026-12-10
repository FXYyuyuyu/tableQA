"""Descriptive follow-up: submitted interaction failures and naturally matched follow-ups."""
import itertools
import json
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path

OUT = Path(__file__).resolve().parent
EXPS = OUT.parent
ROOT = OUT.parents[2]


def read(path):
    return json.loads(path.read_text())


def dev(ds):
    groups = defaultdict(list)
    for row in read(EXPS/'e396_dev_history/history'/f'paired_{ds}.json'):
        groups[row['did']].append((row['tid'],row['arms']['typed_select']))
    counts = Counter(dialogues=len(groups))
    for records in groups.values():
        failed = [j for j,r in records if not r['final']['ts']]
        missing = [j for j,r in records if not r['final']['ts'] and not any(r['slots'])]
        counts['failed'] += bool(failed)
        counts['failed_with_uncovered_wrong_turn'] += bool(missing)
        counts['sole_error_uncovered'] += len(failed) == len(missing) == 1
        counts['sole_error_uncovered_followup'] += len(failed) == len(missing) == 1 and missing[0] > 0
    return counts


@lru_cache(None)
def shape(ds, db, sql):
    path = ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    with closing(sqlite3.connect(f'file:{path}?mode=ro',uri=True)) as con:
        deadline = time.monotonic()+5
        con.set_progress_handler(lambda:int(time.monotonic()>deadline),10000)
        try:
            fields = len(con.execute(sql).description)
            n = con.execute('SELECT COUNT(*) FROM ('+sql.strip().rstrip(';')+')').fetchone()[0]
            return fields,n
        except sqlite3.Error:
            return None


def natural(ds):
    raw = read(ROOT/'data'/ds/'train.json')
    index = defaultdict(list)
    for did,d in enumerate(raw):
        turns=d['interaction']
        for j,t in enumerate(turns[1:],1):
            q=' '.join(t['utterance'].casefold().split()).rstrip('?.! ')
            if q and 'left the chat' not in q:
                index[d['database_id'],q].append((did,j,turns[j-1]['utterance'].strip().casefold(),t['query']))
    ids_path = ('e147_train_mirror/mirror_ids.json' if ds=='sparc' else
                'e326_cosql_train_mirror/dialog_ids_600.json')
    ids = read(EXPS/ids_path)
    chosen = read(EXPS/'e392_history_factorial'/f'selected_{ds}_independent.json')
    labels = {(ids[int(r['did'])],r['tid']): r['labels']['ts'] for r in chosen}
    cases=[]
    dbs=set()
    keys=set()
    unknown=0
    for (db,q),g in index.items():
        for a,b in itertools.combinations(g,2):
            if a[0]==b[0] or a[2]==b[2]:
                continue
            sa,sb = shape(ds,db,a[3]),shape(ds,db,b[3])
            if sa is None or sb is None:
                unknown+=1
                continue
            if sa[0]!=sb[0] or sa[1]==sb[1]:
                continue
            keys.add((db,q))
            dbs.add(db)
            cases.append(dict(db=db,question=q,turns=[a[:2],b[:2]],previous_questions=[a[2],b[2]],
                              gold_rows=[sa[1],sb[1]],archive_ts=[labels.get(a[:2]),labels.get(b[:2])]))
    both=[x for x in cases if None not in x['archive_ts']]
    return dict(pairs=len(cases),question_db_groups=len(keys),databases=len(dbs),unknown_pair_comparisons=unknown,
                both_in_archive=len(both),both_right_in_archive=sum(all(x['archive_ts']) for x in both),cases=cases)


if __name__=='__main__':
    result={ds:dict(dev_failure=dev(ds),train_pairs=natural(ds)) for ds in ('sparc','cosql')}
    (OUT/'direction_audit.json').write_text(json.dumps(result,indent=2))
    for ds,s in result.items():
        print(ds,s['dev_failure'],{k:v for k,v in s['train_pairs'].items() if k!='cases'})
