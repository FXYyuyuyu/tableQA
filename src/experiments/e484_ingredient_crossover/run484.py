"""Paired terminal offspring from independently committed parent traces."""
import argparse
import json
import re
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e480_evidence_arbitration'))
from common480 import ROOT, THINK, chains, execute, groups, read, snapshots, write
from common479 import last_request, mirror
import waves

ARMS = ('plain', 'current', 'anchor', 'cross')
IDENT = re.compile(r'\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\b')
WORD = re.compile(r'\b[A-Za-z_]\w*\b')
INSTRUCTION = ('Return only one SQLite SELECT query. Resolve the latest request using the sequence of user questions. '
               'Optional notes can be mistaken or incomplete. A name or value existing in the database does not establish its relevance.')


def field(trace, label):
    response = THINK.sub('', trace['response'] or '')
    match = re.search(r'^\s*' + label + r'\s*:\s*([^\n\r]+)', response, re.I | re.M)
    return match[1].strip() if match else ''


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def connection(ds, db):
    path = ROOT / 'data' / ds / 'database' / db / (db + '.sqlite')
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)


@lru_cache(maxsize=256)
def schema(ds, db):
    with closing(connection(ds, db)) as conn:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t.lower(): {r[1].lower() for r in conn.execute('PRAGMA table_info(' + quote(t) + ')')} for t in tables}


@lru_cache(maxsize=10000)
def has_value(ds, db, table, col, value):
    with closing(connection(ds, db)) as conn:
        deadline = time.monotonic() + 0.5
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        try:
            stmt = f'SELECT 1 FROM {quote(table)} WHERE {quote(col)} = ? LIMIT 1'
            return conn.execute(stmt, (value,)).fetchone() is not None
        except sqlite3.OperationalError as exc:
            if 'interrupt' in str(exc).lower():
                return False
            raise


def ingredients(ds, db, traces):
    catalog = schema(ds, db)
    rewrite = field(traces[6], 'SELF-CONTAINED')
    if len(rewrite) > 650 or re.search(r'```|\b(?:SQL\s*:|SELECT\b.*\bFROM)\b', rewrite, re.I):
        rewrite = ''
    evidence = {}
    for slot, tag in [(0,'LINK'), (3,'LINK'), (5,'OPS')]:
        raw = field(traces[slot], tag)
        cols = sorted({(t.lower(),c.lower()) for t,c in IDENT.findall(raw)
                       if c.lower() in catalog.get(t.lower(), set())})
        names = {w.lower() for w in WORD.findall(raw)} & catalog.keys()
        literals = re.search(r'\bvalues\s*=\s*\[([^\]]*)\]', raw, re.I)
        values = []
        if literals:
            for token in literals[1].split(',')[:10]:
                left, arrow, path = token.strip().rpartition('->')
                part = IDENT.fullmatch(path.strip())
                if not arrow or not part:
                    continue
                t,c = (x.lower() for x in part.groups())
                value = left.strip().strip("'\042").strip()
                if (t,c) in cols and 0 < len(value) <= 100 and has_value(ds,db,t,c,value):
                    values.append([t+'.'+c,value])
        if names or cols or values:
            evidence['P'+str(slot+1)] = dict(tables=sorted(names), columns=[t+'.'+c for t,c in cols], values=values)
    union = {name: sorted({x for src in evidence.values() for x in src[name]})
             for name in ('tables','columns')}
    union['values'] = sorted({tuple(x) for src in evidence.values() for x in src['values']})
    return dict(rewrite=rewrite, links=union, sources=evidence)


def build(ds):
    table = {(r['did'],r['tid']):r for r in mirror(ds)}
    plan = []
    for d in snapshots(ds):
        did, db = d['did'], d['db']
        tid = len(d['turns'])-1
        if not tid:
            continue
        now, prev = table[did,tid], table[did,tid-1]
        ranked = groups(ds, db, now['sqls'])
        if not ranked:
            continue
        empty = execute(ds,db,now['sqls'][ranked[0][0]])[0] == 'empty'
        if not empty and not (len(ranked)>1 and len(ranked[0])<=4 and len(ranked[1])>=2):
            continue
        trace = chains(d['turns'][tid])
        evidence = ingredients(ds, db, trace)
        status, sig, _ = execute(ds, db, prev['selected'])
        anchor = None
        if status == 'ok' and sum(execute(ds,db,s)[1]==sig for s in prev['sqls']) >= 4:
            preview = waves.packet(ds,db,prev['selected'])
            anchor = {k:preview[k] for k in ('sql','columns','sample') if k in preview}
        plan.append(dict(did=did,db=db,tid=tid,empty=empty,sizes=list(map(len,ranked)),
                         questions=[last_request(chains(t)[0]['question']) for t in d['turns']],
                         ingredients=evidence,anchor=anchor))
    write(HERE/f'plan_{ds}.json',plan)
    print(ds, 'eligible', len(plan), 'anchor',sum(r['anchor'] is not None for r in plan),flush=True)


def generate(ds, components=False):
    plan = read(HERE/f'plan_{ds}.json')
    out = HERE/('components' if components else 'events')
    out.mkdir(exist_ok=True)
    waves.HERE = HERE
    (HERE/'waves_requests'/ds).mkdir(parents=True,exist_ok=True)
    with httpx.Client(timeout=240, trust_env=False, transport=httpx.HTTPTransport(retries=2)) as client:
        def process(r):
            path = out/f"{ds}-{r['did']}.json"
            version = sha256(json.dumps(r,sort_keys=True).encode()).hexdigest()
            if path.exists() and read(path).get('plan_key') == version:
                return
            outputs = {}
            for arm in (('rewrite_only','links_only') if components else ARMS):
                context = dict(schema=waves.ddl(ds,r['db']), questions=r['questions'])
                if arm in ('current','cross'):
                    context['independent_notes'] = {k:r['ingredients'][k] for k in ('rewrite','links')}
                if arm in ('rewrite_only','links_only'):
                    name = 'rewrite' if arm == 'rewrite_only' else 'links'
                    context['independent_notes'] = {name:r['ingredients'][name]}
                if arm in ('anchor','cross') and r['anchor']:
                    context['previous_submitted_query_and_preview'] = r['anchor']
                key, response = waves.request(client, ds, r['did'], 7, context, INSTRUCTION)
                outputs[arm] = dict(sql=waves.parse_sql(response), request=key)
            write(path,dict(did=r['did'],tid=r['tid'],arms=outputs,plan_key=version))
        with ThreadPoolExecutor(max_workers=14) as pool:
            list(pool.map(process,plan))
    print(ds,'generation complete',len(plan),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action',choices=['plan','generate','components'])
    p.add_argument('ds',choices=['sparc','cosql'])
    args = p.parse_args()
    if args.action == 'plan':
        build(args.ds)
    else:
        generate(args.ds, args.action == 'components')
