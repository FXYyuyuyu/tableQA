import json
from collections import defaultdict
from pathlib import Path
from sys import path

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
ROOT = HERE.parents[2]
DATASETS = ('sparc', 'cosql')
CORE = (0, 2, 4, 5, 6)
WAVE = (1, 3)
path.insert(0, str(EXPS/'e476_evolutionary_chains'))
from policy import execute


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False))
    tmp.replace(path)


def panel(ds):
    ids=read(EXPS/'e476_evolutionary_chains'/'panels.json')[ds]['ids']
    folder=EXPS/'e476_evolutionary_chains'/'dialogs'
    return {did:read(folder/f'{ds}-{did}.json') for did in ids}


def ranked_groups(ds, db, sqls, slots):
    groups = defaultdict(list)
    for k in slots:
        status, sig, _ = execute(ds, db, sqls[k])
        if status in ('ok', 'empty'):
            groups[sig].append(k)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def wave_gate(ds, db, sqls):
    groups = ranked_groups(ds, db, sqls, CORE)
    if not groups:
        return 'weak', groups
    lead = groups[0]
    status = execute(ds,db,sqls[lead[0]])[0]
    margin = len(lead) - (len(groups[1]) if len(groups)>1 else 0)
    return ('weak' if status == 'empty' or margin<=1 else
            'middle' if len(lead)<=3 else 'strong'), groups
