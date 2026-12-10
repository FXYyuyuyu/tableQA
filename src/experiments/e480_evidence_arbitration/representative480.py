"""Re-rank within the submitted execution cluster using explicit question contracts."""
import argparse
import pickle
import re
import sqlite3
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from decimal import Decimal
from functools import lru_cache

from sqlglot import exp

from common480 import DATASETS, EXPS, HERE, ROOT, chains, read, snapshots, sqls, write
from common479 import last_request
from e477_components import bound, key, projection, requested_fields
from probes import distinguish

# Import scoring separately from the zero-gold candidate decision.
from score480 import ARCHIVE, ARGS, V, count_pairs, frozen_system, mirror, score_job, submit

SMALL_NUMBERS = dict(zip('zero one two three four five six seven eight nine ten'.split(), range(11)))
NUMBER = r'-?\d+(?:\.\d+)?|' + '|'.join(SMALL_NUMBERS)
COMPARATIVE = re.compile(
    r'\b(at least|at most|more than|greater than|less than|fewer than|'
    r'no fewer than|no more than|no less than|under|over)\s+(' + NUMBER + r')\b', re.I
)
OPS = {
    'at least': exp.GTE, 'no fewer than': exp.GTE, 'no less than': exp.GTE,
    'at most': exp.LTE, 'no more than': exp.LTE,
    'more than': exp.GT, 'greater than': exp.GT, 'over': exp.GT,
    'less than': exp.LT, 'fewer than': exp.LT, 'under': exp.LT,
}
OUTPUT = re.compile(r'\b(?:same|different|unique|distinct|total|number|there|many|average|among|any|all)\b', re.I)


def boundary(node, clause, value):
    for comparison in node.find_all(exp.GT, exp.GTE, exp.LT, exp.LTE):
        owner = comparison.find_ancestor(exp.Where, exp.Having)
        column, literal = comparison.left, comparison.right
        if (owner is not None and owner.key == clause and isinstance(column,(exp.Column, exp.Count))
                and isinstance(literal,exp.Literal) and literal.is_number and Decimal(literal.this) == value):
            yield comparison


def neutral(node, comparison):
    copied = node.copy()
    if comparison is None:
        return copied
    for c in copied.find_all(exp.GT, exp.GTE, exp.LT, exp.LTE):
        if key(c) == key(comparison):
            c.replace(exp.EQ(this=c.left.copy(), expression=c.right.copy()))
            return copied
    raise ValueError('boundary predicate vanished')


@lru_cache(maxsize=256)
def primary(ds, db, table):
    source = ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    with closing(sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True)) as con:
        return tuple(c[1].casefold() for c in con.execute('SELECT * FROM pragma_table_info(?)',(table,)) if c[5])


def grain(question, node, ds, db):
    grouping = node.args.get('group')
    if not grouping or len(grouping.expressions) != 1 or not isinstance(grouping.expressions[0],exp.Column):
        return None
    col = grouping.expressions[0]
    table = col.table
    pks = primary(ds,db,table)
    name = table.casefold().removesuffix('s')
    if len(pks) != 1 or len(name) < 4:
        return None
    pattern = r'\b(?:for\s+each|per|each|every)\s+' + re.escape(name) + r's?\b'
    if not re.search(pattern,question,re.I) or re.search(r'\b(?:by name|same name|each name)\b',question,re.I):
        return None
    return table, col.name, pks[0]


def proposal(ds, db, q, old, alt):
    q = last_request(q)
    a,b = bound(ds,db,old),bound(ds,db,alt)
    if a is None or b is None or key(a) == key(b):
        return None
    hits = list(COMPARATIVE.finditer(q))
    if len(hits) == 1 and not re.search(r'\b(?:not|never|except)\b', q, re.I):
        want = OPS[hits[0][1].casefold()]
        value = hits[0][2].casefold()
        literal = Decimal(SMALL_NUMBERS.get(value,value))
        for clause in ('where','having'):
            current = list(boundary(a,clause,literal))
            other = list(boundary(b,clause,literal))
            if len(current) != 1 or len(other) != 1:
                continue
            x,y = current[0],other[0]
            if (not isinstance(x,want) and isinstance(y,want) and key(neutral(a,x)) == key(neutral(b,y))
                    and isinstance(x, (exp.GT,exp.GTE)) == isinstance(y,(exp.GT,exp.GTE))):
                field = y.left
                return ('boundary', (field.table,field.name,literal) if isinstance(field,exp.Column) else None)
    fields = requested_fields(q)
    if fields and all(x and not OUTPUT.search(' '.join(x)) for x in fields) and projection(ds,db,alt) == fields:
        if projection(ds,db,old) != fields:
            both = [n.copy() for n in (a,b)]
            for node in both:
                node.set('expressions', [])
            if key(both[0]) == key(both[1]):
                return ('projection', None)
    left,right = grain(q,a,ds,db),grain(q,b,ds,db)
    if left and right and left[0] == right[0] and left[1] != right[1] and right[1] == right[2]:
        both = [n.copy() for n in (a,b)]
        for node in both:
            node.set('group',None)
        if key(both[0]) == key(both[1]):
            return ('grain',right)
    return None


def quote(identifier):
    return '"' + identifier.replace('"','""') + '"'


def change_boundary(con, info):
    table, col, value = info
    # Existing rows keep their other conditions; identifiers came from a bound schema.
    columns = con.execute('SELECT * FROM pragma_table_info(?)',(table,)).fetchall()
    if any(c[1].casefold() == col.casefold() and c[5] for c in columns):
        return 0
    tab, field = quote(table),quote(col)
    cursor = con.execute(f'UPDATE OR IGNORE {tab} SET {field}=? WHERE rowid IN '
                         f'(SELECT rowid FROM {tab} WHERE {field} IS NOT NULL LIMIT 12)',(str(value),))
    return cursor.rowcount


def duplicate_entity(con, info):
    table, _, pk = info
    tab, identity = quote(table),quote(pk)
    columns = con.execute(f'PRAGMA table_info({tab})').fetchall()
    a = con.execute(f'SELECT * FROM {tab} ORDER BY {identity} LIMIT 1').fetchone()
    if a is None:
        return 0
    idx = next(i for i,c in enumerate(columns) if c[1].casefold() == pk.casefold())
    row = list(a)
    if isinstance(row[idx],int):
        row[idx] = con.execute(f'SELECT MAX({identity}) FROM {tab}').fetchone()[0]+1
    elif isinstance(row[idx],str):
        row[idx] += '__counterfactual'
    else:
        return 0
    return con.execute(f"INSERT OR IGNORE INTO {tab} VALUES ({','.join('?' for _ in row)})",row).rowcount


def outputs(con, sqls):
    outcomes = []
    for s in sqls:
        cur = con.execute(s)
        rows = cur.fetchmany(3001)
        if not cur.description or len(rows) > 3000:
            return None
        outcomes.append((len(cur.description),Counter(tuple(map(repr,r)) for r in rows)))
    return outcomes


def witness(ds,db,old,alt,proposal):
    kind, spec = proposal
    if spec is None:
        return False
    path = ROOT/'data'/ds/'database'/db/(db+'.sqlite')
    if path.stat().st_size > 32*1024*1024:
        return False
    with (closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)) as src,
          closing(sqlite3.connect(':memory:')) as dst):
        src.backup(dst)
        start = time.monotonic()
        dst.set_progress_handler(lambda: int(time.monotonic()-start>0.6), 10000)
        try:
            edits = (change_boundary if kind == 'boundary' else duplicate_entity)(dst,spec)
            if not edits:
                return False
            dst.execute('PRAGMA query_only=ON')
            pair = outputs(dst, [old,alt])
            return bool(pair and pair[0] != pair[1])
        except sqlite3.Error:
            return False


def select_representatives(ds, row, system, default):
    db, q = row['db'], row['q']
    previous = system.exq(default['sql'],db)
    if previous is None or not row['tid']:
        return {},[],None
    by_sql = {}
    for c in row['cands']:
        if c['sql'] == default['sql']:
            continue
        x = system.exq(c['sql'],db)
        if x is not None and x['sig'] == previous['sig']:
            by_sql.setdefault(c['sql'],[]).append(c)
    considered, supported = [], {'generic': [], 'targeted': []}
    for sql,cands in by_sql.items():
        hit = proposal(ds,db,q,default['sql'],sql)
        if not hit:
            continue
        generic = bool(distinguish(db,default['sql'],sql))
        targeted = witness(ds,db,default['sql'],sql,hit)
        considered.append(dict(kind=hit[0],slots=[c['slot'] for c in cands],generic=generic,targeted=targeted))
        if generic:
            supported['generic'].extend(cands)
        if generic or targeted:
            supported['targeted'].extend(cands)
    return {mode:system.stage2(cands,db,ctx=row.get('ctx')) for mode,cands in supported.items() if cands}, considered, previous['sig']


def run(ds):
    table = list(mirror(ds))
    meta = read(EXPS/'e383_baseline_interface'/f'pool_{ds}_scoped_values.json')
    selected = read(EXPS/'e392_history_factorial'/f'selected_{ds}_independent.json')
    system = frozen_system()
    work = [dict(r,cands=[dict(slot=k,sql=s,r4=False) for k,s in enumerate(t['sqls'])])
            for r,t in zip(meta,table)]
    raw = {d['did']: [sqls(chains(t)) for t in d['turns']] for d in snapshots(ds)}
    cache = pickle.loads((ARCHIVE/'candidate_cache.pkl').read_bytes())
    for r in work:
        candidates = r['cands']
        for k,s in enumerate(raw[r['did']][r['tid']]):
            pkt = cache[ds,s,r['gold'],r['db']]['value']
            assert pkt['sql'] == candidates[k]['sql']
            candidates[k].update(raw=s,r4=pkt['r4'])
            for query,result in pkt['executions'].items():
                system._E[r['db'],query] = result
    system.set_ctx(work)
    frozen = V.C.Selector(system)
    next_steps = {m: V.C.Selector(system) for m in ('generic','targeted')}
    modes = ('archive','generic','targeted')
    states = {}
    events = []
    report = Counter()
    tasks, labels = set(), {}
    for i,(r,ref,before) in enumerate(zip(work,table,selected)):
        db, q = r['db'],r['q']
        if not r['tid']:
            states.clear()
        frozen.index = i
        default = frozen.choose(r)
        assert (default['slot'],default['sql']) == (before['slot'],before['sql'])
        hits, considered, sig = select_representatives(ds,r,system,default)
        correct_in_win = []
        if sig is not None and r['tid']:
            for candidate,ok in zip(r['cands'],ref['correct']):
                x = system.exq(candidate['sql'],db)
                if x is not None and x['sig'] == sig:
                    correct_in_win.append(ok)
            if not ref['labels']['ts'] and any(correct_in_win):
                report['correct_peer_final_wrong'] += 1
                report['correct_peer_default_wrong'] += not ref['correct'][default['slot']]
        row = dict(did=r['did'],tid=r['tid'],db=db,arms={},labels={},coverage={m:ref['correct'] for m in modes})
        path = ROOT/'data'/ds/'database'/db/(db+'.sqlite')
        for mode in modes:
            reason = None
            if mode == 'archive':
                chosen = default
            else:
                arb = next_steps[mode]
                arb.index = i
                chosen = arb.choose(r)
                if chosen['sql'] == default['sql'] and mode in hits:
                    chosen = hits[mode]
                    arb.ledger[str(r['did'])] = V.C.T.contract(chosen['sql'],db,q)
                    reason = 'chosen'
                    report[mode+'_changes'] += 1
            out, states[mode], _ = submit(q,chosen['sql'],path,states.get(mode))
            label = ('train',ds,db,out,r['gold'])
            row['arms'][mode] = dict(chosen=out,slot=chosen['slot'],reason=reason)
            if mode == 'archive':
                assert out == ref['selected']
                labels[label] = ref['labels']
            else:
                tasks.add(label)
        if considered:
            report['rows_contract_matched'] += 1
            report['rows_generic_witness'] += any(x['generic'] for x in considered)
            report['rows_targeted_witness'] += any(x['targeted'] for x in considered)
            row['contracts'] = considered
            row['q'] = q
        row['gold'] = r['gold']
        events.append(row)
    with ProcessPoolExecutor(6) as pool:
        labels.update(pool.map(score_job,sorted(tasks-labels.keys()),chunksize=2))
    for r in events:
        r['labels'] = {m:labels['train',ds,r['db'],r['arms'][m]['chosen'],r['gold']] for m in modes}
    result = dict(census=report, comparisons={f'{a}-{b}':count_pairs(events,a,b)
                 for a,b in [('generic','archive'),('targeted','archive'),('targeted','generic')]},
                 cases=[r for r in events if 'contracts' in r or any(
                        r['labels'][a]['ts'] != r['labels']['archive']['ts'] for a in ('generic','targeted'))])
    write(HERE/f'representative_{ds}.json',result)
    print(ds,dict(report),[(k,v['followup_ts']) for k,v in result['comparisons'].items()],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('ds',choices=DATASETS)
    run(p.parse_args(ARGS).ds)
