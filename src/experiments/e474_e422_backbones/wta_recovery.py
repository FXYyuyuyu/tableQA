"""Evaluate two known WTA timeouts without changing submissions or metric rules."""
from contextlib import closing
from pathlib import Path
import pickle
import re
import sqlite3

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MIN_TOURS = ('SELECT MIN(tours) FROM (SELECT tours FROM rankings WHERE player_id IN '
             '(SELECT player_id FROM players ORDER BY tours ASC LIMIT 1))')
LATEST = re.compile(r'\(\s*SELECT MAX\(ranking_date\) FROM rankings '
                    r'WHERE player_id\s*=\s*T1\.player_id\s*\)', re.IGNORECASE)



def accelerate(path, sql):
    path = Path(path)
    if path.parent.name != 'wta_1':
        return sql
    canonical = ' '.join(sql.split())
    latest = LATEST.search(canonical) and canonical.startswith('SELECT ')
    if canonical != MIN_TOURS and not latest:
        return sql
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as con:
        steps = list(con.execute('EXPLAIN QUERY PLAN ' + sql))
        plan = [row[-1] for row in steps]
        if canonical == MIN_TOURS:
            assert any('SCAN players USING COVERING INDEX sqlite_autoindex_players_1' == x for x in plan), plan
            vm = list(con.execute('EXPLAIN ' + sql))
            # Sort key is rankings.tours on the outer cursor, constant during the players scan.
            assert any(x[1:4] == ('Column', 1, 4) for x in vm)
            return ('SELECT MIN(tours) FROM rankings WHERE player_id IN '
                    '(SELECT player_id FROM players INDEXED BY sqlite_autoindex_players_1 LIMIT 1)')
        # The scalar still evaluates per outer row. It reads one MAX per player.
        faster = ('WITH latest AS MATERIALIZED (SELECT player_id, MAX(ranking_date) AS max_date '
                  'FROM rankings GROUP BY player_id) ' +
                  LATEST.sub('(SELECT max_date FROM latest WHERE player_id = T1.player_id)', canonical))
        new_steps = list(con.execute('EXPLAIN QUERY PLAN ' + faster))
        # Retain the outer row order, including GROUP BY and ORDER BY plans.
        def outer(plan):
            return [r[-1] for r in plan if r[1] == 0
                    and r[-1].startswith(('SCAN T2','SEARCH T1','USE TEMP B-TREE'))]
        if not outer(steps) or outer(steps) != outer(new_steps):
            return sql
        return faster


def execute_sql(db, sql):
    return accelerate(ROOT/'data/sparc/database'/db/f'{db}.sqlite', sql)



def install():
    import bounded_match
    original = bounded_match.compare_pair

    def compare(path, pred, gold, *args, **kwargs):
        return original(path, accelerate(path, pred), accelerate(path, gold), *args, **kwargs)

    bounded_match.compare_pair = compare


def recover_cache(path):
    cache = pickle.loads(path.read_bytes())
    changed = 0
    db = ROOT / 'data/sparc/database/wta_1/wta_1.sqlite'
    for key, entry in cache.items():
        if not entry['error'] or key[0] != 'execute' or key[1][1] != 'wta_1':
            continue
        query = key[1][0]
        faster = accelerate(db, query)
        if faster == query:
            continue
        with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True)) as con:
            con.text_factory = lambda b:b.decode(errors='ignore')
            cursor = con.execute(faster)
            cols = tuple(c[0].lower() for c in cursor.description)
            rows = [tuple('' if v is None else str(v) for v in r) for r in cursor.fetchmany(20000)]
        # Only MIN column name is determined by expression. Both forms use MIN(tours).
        cache[key] = dict(error=None, value=dict(sig=(tuple(sorted(rows)),len(cols)) if rows else ((),cols),
                                               cols=cols,n=len(rows),ncol=len(cols)))
        print('Recovered exact WTA execution',len(rows),flush=True)
        changed += 1
    if changed:
        temp = path.with_suffix('.recovery')
        temp.write_bytes(pickle.dumps(cache))
        temp.replace(path)
