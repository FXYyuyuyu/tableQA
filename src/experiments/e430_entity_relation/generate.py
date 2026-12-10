import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
EXPS = OUT.parent
sys.path.insert(0, str(EXPS/'e420_exclusion_transfer'))
from run_panel import ROOT, SETS, schema, layout, read, write, trial, transcript
from relation import entity_relation, compile_sql, REFER, NAME


def panel(ds):
    groups = defaultdict(list)
    for r in read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json'):
        seq = groups[r['did'],r['db']]
        assert r['tid'] == len(seq)
        seq.append(r['q'])
    selected, counts = [], defaultdict(int)
    def rank(item):
        return hashlib.sha256(f'e430|{ds}|{item}'.encode()).digest()
    for did,db in sorted(groups, key=rank):
        qs = groups[did,db]
        if counts[db] < 2 and any(REFER.search(q) for q in qs[1:]):
            selected.append(dict(did=did, db=db, qs=qs))
            counts[db] += 1
            if len(selected) == 120:
                break
    return selected


def generate(job):
    ds, d, schema_text, tables = job
    outputs = []
    prev = dict(plain='', relation='')
    for j,q in enumerate(d['qs']):
        record, completed = {}, {}
        for arm, previous in prev.items():
            user = schema_text
            if j:
                user += transcript(d['qs'][:j])+'\nPredicted SQL for preceding question:\n'+(previous or '(unavailable)')+'\n'
            feature = entity_relation(previous,q,tables) if arm == 'relation' else None
            if feature:
                table, expression = feature
                user += (f'Optional SQLite relation {NAME} has all columns of {table} and exactly the rows of '
                         f'this definition: {expression.sql(dialect="sqlite")}. Reference it by name if the request '
                         'continues that population. The original tables are available for a changed population.\n')
            user += f'User {j+1}: '+q
            if user not in completed:
                name = f"{ds}-{d['did']}-{j}-{arm}"
                trial.generate((name,trial.PLAIN,user))
                completed[user] = name
            name = completed[user]
            raw = read(OUT/'answers'/(name+'.json'))['sql']
            sql, used = compile_sql(raw or '',feature)
            record[arm] = dict(sql=sql, name=name, offered=bool(feature), used=used)
        prev = {arm:a['sql'] for arm,a in record.items()}
        outputs.append(record)
    write(OUT/'dialogs'/f"{ds}-{d['did']}.json", outputs)


if __name__ == '__main__':
    trial.OUT = OUT
    for sub in ('answers','dialogs'): (OUT/sub).mkdir(exist_ok=True)
    tasks=[]
    for ds in SETS:
        selected=panel(ds)
        write(OUT/f'panel_{ds}.json', selected)
        schemas = {v['db_id']:v for v in read(ROOT/'data'/ds/'tables.json')}
        for d in selected:
            meta=schemas[d['db']]
            header='SQLite schema:\n'+schema(ds,d['db'])[0]+'\nForeign keys: '+layout(meta)+'\n'
            tasks.append((ds,d,header,{n.lower() for n in meta['table_names_original']}))
        print(ds,len(selected),sum(len(d['qs']) for d in selected),flush=True)
    with ThreadPoolExecutor(24) as pool:
        list(pool.map(generate,tasks))
