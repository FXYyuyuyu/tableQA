"""Route the next seven calls using only the previous seven SQL predictions."""
import json
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
ROOT = HERE.parents[2]
ARMS = ('independent', 'x', 'm1', 'm2', 'm3', 'evo')


@lru_cache(maxsize=512)
def execute(dataset, db, sql):
    if not sql:
        return 'error', None, []
    path = ROOT / 'data' / dataset / 'database' / db / (db + '.sqlite')
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as conn:
        deadline = time.monotonic() + 4
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10000)
        try:
            cursor = conn.execute(sql)
            rows = cursor.fetchmany(20001)
            if len(rows) > 20000:
                return 'unknown', None, []
            cols = tuple(col[0].lower() for col in cursor.description)
            bag = tuple(sorted(tuple(map(repr, row)) for row in rows))
            sample = [[str(v)[:64] if v is not None else None for v in row[:8]] for row in rows[:2]]
            return ('ok' if rows else 'empty'), (len(cols), bag, () if rows else cols), sample
        except sqlite3.Error as exc:
            return ('unknown' if 'interrupt' in str(exc).lower() else 'error'), None, []


def route(sqls, evidence):
    assert len(sqls) == len(evidence) == 7
    groups = defaultdict(list)
    for k, (status, sig, _) in enumerate(evidence):
        if status in ('ok', 'empty'):
            groups[sig].append(k)
    ranked = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    actions = {}
    if not ranked:
        return actions
    win = ranked[0]
    if len(win) < 3 or evidence[win[0]][0] != 'ok' or (len(ranked) > 1 and len(ranked[1]) == len(win)):
        return actions
    runner = next((g for g in ranked[1:] if len(g) >= 2 and evidence[g[0]][0] == 'ok'), None)
    weak = []
    for k, (status, sig, _) in enumerate(evidence):
        if status == 'error':
            weak.append((0, k, 'error'))
        elif status in ('empty', 'ok') and len(groups[sig]) == 1:
            if status == 'empty' or len(win) >= 4:
                weak.append((1 if status == 'empty' else 2, k, status))
    if weak:
        _, k, reason = min(weak)
        actions[k] = {'role': 'receive', 'donor': (runner or win)[0], 'reason': reason,
                      'runner': bool(runner), 'votes': len(win)}
    if len(win) >= 5:
        counts = Counter(sqls[k].strip() for k in win)
        k = max(win, key=lambda i: (counts[sqls[i].strip()] > 1, i))
        actions[k] = {'role': 'explore', 'votes': len(win)}
    return actions


def operation(arm, action):
    if action and action['role'] == 'receive' and arm in ('evo', 'x', 'm1', 'm2'):
        return 'm2' if arm == 'evo' else arm
    if action and action['role'] == 'explore' and arm in ('m3', 'evo'):
        return 'm3'
    return None


def note(op, slot, action, sqls, evidence):
    if op == 'm3':
        return ('Check which output fields the latest question requests, including whether an ordering '
                'field should also be displayed. If it refers to a previously displayed value, decide '
                'whether it denotes those specific rows or all members with that value. Use the wording.')
    if op == 'm2':
        choices = [{'sql': sqls[k], 'status': evidence[k][0], 'sample_rows': evidence[k][2]}
                   for k in (slot, action['donor'])]
        return ('Two predictions for the previous question follow (your own first). Their execution '
                'samples are partial. Use the current wording to retain or revise filters, entities and '
                'fields. Either prediction may be wrong.\n' + json.dumps(choices, ensure_ascii=False))
    return ''
