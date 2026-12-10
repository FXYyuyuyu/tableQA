"""Shared dialogue replay, database partition and paired TS scoring."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent


def load():
    return [r for split in ('train','dev') for ds in ('sparc','cosql')
            for r in json.loads((H/f'{split}_{ds}.json').read_text())]


def digest(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'big')


def partition(r):
    if r['split']=='dev':
        return 'dev'
    return 'cal' if digest(r['db'])%5==0 else 'fit'


def contexts(rows):
    for i,r in enumerate(rows):
        if 'alt' not in r or (partition(r)=='fit' and r['base']==r['alt']):
            continue
        yield i,False
        if partition(r)!='fit' and 'alt' in rows[i-1]:
            yield i,True


def swap(r):
    return bool(digest(f"{r['db']}/{r['did']}/{r['tid']}")%2)


def replay(rows, scores, threshold):
    decisions = []
    for i,r in enumerate(rows):
        switched = bool(r['tid'] and decisions[-1])
        score = scores.get((i, switched))
        decisions.append(score is not None and score > threshold)
    return decisions


def metrics(rows, picks, indices):
    dialogs = {}
    w = l = changes = 0
    for i in indices:
        r = rows[i]
        before = r['base']
        after = r['alt'] if picks[i] else before
        changes += picks[i]
        w += after and not before
        l += before and not after
        pair = dialogs.setdefault((r['ds'],r['did']),[True,True])
        pair[0] &= before
        pair[1] &= after
    return dict(turns=len(indices),dialogs=len(dialogs),changes=changes,fix=w,harm=l,
                im_fix=sum(b and not a for a,b in dialogs.values()),
                im_harm=sum(a and not b for a,b in dialogs.values()))


def summary(rows, scores, threshold):
    picks = replay(rows,scores,threshold)
    return {ds:metrics(rows,picks,[i for i,r in enumerate(rows) if r['ds']==ds and partition(r)=='dev'])
            for ds in ('sparc','cosql')}
