"""F1: deterministic projection fixer (targets the 22% of e014 fails = SELECT * vs named, same join).

The projection convention is predictable from the question but Qwen3-8B under-follows it as a prompt
rule (H2 tie on Qwen). This rewrites the OUTER SELECT list deterministically, post-generation:
  - refine ("of these/those, which ..."): inherit the previous committed projection (* stays *);
  - "(what/which) are/is (all) the <attribute> of ..." where <attribute> matches a column: SELECT it;
  - whole-entity ("what/who are (all) the <entity>", no attribute): SELECT *.
Conservative: only touches the outer projection, only on high-confidence cues; leaves FROM/WHERE/etc."""
import re

import sqlglot
from sqlglot import exp

# attribute nouns that, when the ASKED thing, mean "select this column" (mapped by fuzzy col match)
_ATTR = ['name', 'names', 'code', 'codes', 'abbreviation', 'abbreviations', 'id', 'ids',
         'title', 'titles', 'city', 'cities', 'country', 'countries', 'age', 'ages',
         'population', 'capacity', 'year', 'years', 'date', 'dates', 'address', 'phone']
_WHOLE = re.compile(r'^\s*(what|which|who|show|list|give)\s+(is|are|me)?\s*(all\s+)?(the\s+)?', re.I)
_REFINE = re.compile(r'\b(of|among|from)\s+(these|those|them)\b|\bof this\b', re.I)
_COUNT = re.compile(r'\bhow many\b|\bnumber of\b|\bcount of\b|\btotal number\b', re.I)


def _outer_select(ast):
    if isinstance(ast, exp.Select):
        return ast
    return ast.find(exp.Select)


def _cols_of_from(ast, schema_db):
    """columns available in the query's FROM tables (lowercased)."""
    tabs = {t.name.lower() for t in ast.find_all(exp.Table) if t.name}
    cols = set()
    for tab in tabs:
        cols |= schema_db.get('by_tab', {}).get(tab, set())
    return tabs, cols


def _has_star(sel):
    return any(list(e.find_all(exp.Star)) for e in sel.expressions)


def _named_cols(sel):
    return [c.name.lower() for e in sel.expressions for c in e.find_all(exp.Column) if c.name]


def fix(sql, question, prev_sql, schema_db):
    """Return (new_sql, changed_bool). schema_db: {'by_tab': {tab: set(cols)}}."""
    if not sql or _COUNT.search(question or ''):
        return sql, False
    try:
        ast = sqlglot.parse_one(sql.replace('"', "'"), read='sqlite')
    except Exception:
        return sql, False
    if ast is None:
        return sql, False
    sel = _outer_select(ast)
    if sel is None or sel.find(exp.AggFunc):        # don't touch aggregates
        return sql, False
    q = ' ' + (question or '').lower().strip() + ' '

    # 1) refine: inherit previous projection style (the strongest, safest rule)
    if _REFINE.search(q) and prev_sql:
        try:
            pa = sqlglot.parse_one(prev_sql.replace('"', "'"), read='sqlite')
            ps = _outer_select(pa)
        except Exception:
            ps = None
        if ps is not None and not ps.find(exp.AggFunc):
            if _has_star(ps) and not _has_star(sel):
                sel.set('expressions', [exp.Star()])
                return ast.sql(dialect='sqlite'), True
            # prev named -> current should not be * (narrow to prev's columns if they exist here)
            if not _has_star(ps) and _has_star(sel):
                pcols = _named_cols(ps)
                _, avail = _cols_of_from(ast, schema_db)
                if pcols and all(c in avail for c in pcols):
                    sel.set('expressions', [exp.column(c) for c in pcols])
                    return ast.sql(dialect='sqlite'), True
        return sql, False

    # 2) asked attribute -> select that column (pred is *): "what are all the airport NAMES"
    if _WHOLE.search(q) and _has_star(sel):
        tabs, avail = _cols_of_from(ast, schema_db)
        asked = [a for a in _ATTR if re.search(r'\b' + a + r'\b', q)]
        if asked:
            # map the asked attribute noun to an actual column (exact or contains)
            for a in asked:
                singular = a[:-1] if a.endswith('s') else a
                match = next((c for c in avail if c == a or c == singular or singular in c), None)
                if match:
                    sel.set('expressions', [exp.column(match)])
                    return ast.sql(dialect='sqlite'), True
    return sql, False
