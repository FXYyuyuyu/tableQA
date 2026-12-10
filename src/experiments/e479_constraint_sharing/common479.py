import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
ROOT=HERE.parents[2]
DATASETS=('sparc','cosql')
sys.path.insert(0,str(EXPS/'e477_seven_call_evidence'))
from e477_common import execute, read, write

TYPES={
    'of_these':r"\bof\s+(?:these|those|them)\b",
    'among_them':r"\b(?:among|from|within|out of)\s+(?:these|those|them)\b",
    'same':r"\b(?:same|previous|above)\s+(?:set|group|list|results?|rows?|records?|ones?|people|students|employees|companies)\b",
    'deictic':r"\b(?:this|that|these|those|them|their|same|previous|above)\b"
}
PATTERNS={k:re.compile(v,re.I) for k,v in TYPES.items()}
RESET=re.compile(r'\b(?:instead|regardless|across all|all other|others|other than|except|exclude|excluding|not in|not among|without|no longer|any other|different|overall)\b',re.I)


def last_request(question):
    segments=[s.strip() for s in question.split('|') if s.strip()]
    return segments[-1] if segments else ''


def kind(question):
    question=last_request(question)
    return next((label for label,p in PATTERNS.items() if p.search(question)), 'other')


def narrow_scope(question):
    return kind(question) in ('of_these','among_them','same') and not RESET.search(last_request(question))


def signature(ds,db,sql):
    return execute(ds,db,sql)[1]


def groups(ds,db,sqls,slots=range(7)):
    distinct=defaultdict(list)
    for k in slots:
        answer=signature(ds,db,sqls[k])
        if answer is not None:
            distinct[answer].append(k)
    return sorted(distinct.values(),key=lambda g:(-len(g),g[0]))


def mirror(ds):
    base=read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    labels=read(EXPS/'e448_cluster_scores'/f'calibration_{ds}.json')
    final=read(EXPS/'e422_observed_exclusion'/f'paired_train_{ds}.json')
    assert len(base)==len(labels)==len(final)
    for i,(row,c,y) in enumerate(zip(base,labels,final)):
        assert (row['did'],row['tid'])==(c['did'],c['tid'])==(y['did'],y['tid'])
        assert row['db']==y['db']
        yield dict(index=i,did=row['did'],tid=row['tid'],db=row['db'],q=row['q'],
                   sqls=c['sqls'],correct=c['flags'],selected=y['sql'],labels=c['base'])


def snapshots(ds):
    with (EXPS/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open() as spine:
        for d in map(json.loads,spine):
            yield d
