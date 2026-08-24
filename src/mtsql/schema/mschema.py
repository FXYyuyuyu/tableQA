"""M-Schema (XGenerationLab/M-Schema, XiYan-SQL): semi-structured schema representation.

Per column: (name:TYPE, [Primary Key,] description, Examples: [v1, v2, v3]); tables as
"# Table:" blocks; centralized【Foreign keys】list. vs our DDL rep this ADDS the
natural-language column names from tables.json (real new information the DDL never carried)
and per-column example values (vs 3 question-scored whole rows).
"""
import os
import sqlite3
from mtsql.common import dataset_dir, read_json

_CACHE = {}


def _examples(db_path, tab, col, k=3, maxlen=24):
    try:
        conn = sqlite3.connect(db_path)
        conn.text_factory = lambda b: str(b, 'utf-8', 'ignore')
        cur = conn.cursor()
        vals = []
        for (v,) in cur.execute(
                f'SELECT DISTINCT "{col}" FROM "{tab}" WHERE "{col}" IS NOT NULL LIMIT {k}'):
            s = str(v).strip()
            if s:
                vals.append(s[:maxlen] + ('…' if len(s) > maxlen else ''))
        conn.close()
        return vals
    except Exception:
        return []


def build_mschema(dataset, db_id):
    key = (dataset, db_id)
    if key in _CACHE:
        return _CACHE[key]
    dbs = {d['db_id']: d for d in read_json(os.path.join(dataset_dir(dataset), 'tables.json'))}
    db = dbs[db_id]
    tabs = db['table_names_original']
    cols = db['column_names_original']            # [(tab_idx, name)]
    ncols = db['column_names']                    # natural-language names = the descriptions
    types = db['column_types']
    pks = set(db['primary_keys'])
    db_path = os.path.join(dataset_dir(dataset), 'database', db_id, db_id + '.sqlite')

    lines = [f'【DB_ID】 {db_id}', '【Schema】']
    for ti, tab in enumerate(tabs):
        lines.append(f'# Table: {tab}')
        lines.append('[')
        for ci, (cti, cname) in enumerate(cols):
            if cti != ti:
                continue
            parts = [f'{cname}:{types[ci].upper()}']
            if ci in pks:
                parts.append('Primary Key')
            desc = ncols[ci][1]
            if desc and desc.lower() != cname.lower().replace('_', ' '):
                parts.append(desc)
            ex = _examples(db_path, tab, cname)
            if ex:
                parts.append(f'Examples: [{", ".join(ex)}]')
            lines.append(f'({", ".join(parts)}),')
        lines.append(']')
    fks = ['【Foreign keys】']
    for a, b in db['foreign_keys']:
        ta, ca = tabs[cols[a][0]], cols[a][1]
        tb, cb = tabs[cols[b][0]], cols[b][1]
        fks.append(f'{ta}.{ca}={tb}.{cb}')
    if len(fks) > 1:
        lines += fks
    out = '\n'.join(lines)
    _CACHE[key] = out
    return out
