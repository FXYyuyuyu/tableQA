"""Schema loader: {db_id: {tables, cols, by_tab, col_type, pk, fk}} from tables.json.

col_type/pk/fk feed the grounding (φ_ground) and schema (φ_schema) evidence.
"""
import json
import os


def load(tables_path=os.path.join('data', 'sparc', 'tables.json')):
    dbs = json.load(open(tables_path, encoding='utf-8'))
    out = {}
    for db in dbs:
        tabs = [t.lower() for t in db['table_names_original']]
        cols_orig = db['column_names_original']
        types = db['column_types']
        by_tab = {t: set() for t in tabs}
        col_type = {}
        for idx, (ti, cn) in enumerate(cols_orig):
            if ti >= 0:
                by_tab[tabs[ti]].add(cn.lower())
                col_type.setdefault(cn.lower(), types[idx].lower())
        allcols = set().union(*by_tab.values()) if by_tab else set()

        def colkey(i):
            ti, cn = cols_orig[i]
            return f'{tabs[ti]}.{cn.lower()}' if ti >= 0 else cn.lower()

        pk = {cols_orig[i][1].lower() for i in db['primary_keys']}
        fk = {frozenset({colkey(a), colkey(b)}) for a, b in db['foreign_keys']}
        out[db['db_id']] = {'tables': set(tabs), 'cols': allcols, 'by_tab': by_tab,
                            'col_type': col_type, 'pk': pk, 'fk': fk}
    return out
