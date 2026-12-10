"""Experiment-only resource retrieval. No evaluation labels enter this module."""
import json
from functools import lru_cache
from pathlib import Path

from resource_audit import STOP, tokens

ROOT = Path(__file__).resolve().parents[3]
BANK = 'src/experiments/e340_error_targeted/contrast2_bank_reviewed.jsonl'
CONTENT_STOP = STOP | set('number count names name ids id total average maximum minimum most least highest lowest different unique distinct information details return get there where whose taken enrolled per first last before after only more less'.split())


@lru_cache(None)
def bank():
    return list(map(json.loads,(ROOT/BANK).read_text().splitlines()))


def retrieve(db, prev_q, q, k=3):
    from mtsql.planning.transition import keep_db
    key = tokens(prev_q+' '+q)-CONTENT_STOP
    rows = []
    for b in bank():
        if b['db']==db or not keep_db(b['db']) or bool(b['prev_q'])!=bool(prev_q):continue
        bt=tokens((b['prev_q'][-1] if b['prev_q'] else '')+' '+b['q'])-CONTENT_STOP
        shared=key&bt
        if not shared:continue
        rows.append((len(shared)/max(1,len(key|bt)),b))
    return [b for _,b in sorted(rows,key=lambda x:-x[0])[:k]]


def install():
    import mtsql.gen.structured as structured
    original=structured._lesson_block

    def patched(path, db_id, prev_q, q, k, *args, **kwargs):
        hits=retrieve(db_id,prev_q,q,k)
        if not hits:
            return original(path,db_id,prev_q,q,k,*args,**kwargs)
        return hits[0]['header']+''.join(x['render'] for x in hits)+'\n'
    structured._lesson_block=patched
