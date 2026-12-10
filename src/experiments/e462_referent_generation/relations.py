"""Build and inline one-column relations from a chain's own previous SELECT."""
import re
from sqlglot import exp, parse_one, errors

MARKERS = ('prior_entities', 'prior_display')
CUE = re.compile(r"\b(it|its|those|these|them|their|they|there|same|which ones|what about|how about|also|instead|among|previous)\b", re.I)
STOP = set('what which where whose from were have with that this show list give many please thank there their name names which these those number only tell want would could about each what were more than them does most different'.split())

def trigger(q, previous):
    def words(s):
        return set(re.findall(r'[a-z]{4,}', s.lower())) - STOP
    return bool(CUE.search(q) or words(q) & words(previous))

def relations(sql, schema):
    try:
        tree = parse_one(sql, read='sqlite')
    except errors.SqlglotError:
        return {}
    if not isinstance(tree, exp.Select) or not tree.args.get('where') or len(tree.expressions) != 1:
        return {}
    if any(tree.args.get(k) for k in ('group','having','with_','offset')) or tree.find(exp.Window):
        return {}
    value = tree.expressions[0].unalias()
    if not isinstance(value, exp.Column) or value.is_star:
        return {}
    source = tree.args.get('from_')
    if not source:
        return {}
    sources = [source.this] + [j.this for j in tree.args.get('joins', [])]
    if any(not isinstance(t, exp.Table) or t.name.lower() not in schema for t in sources):
        return {}
    owners = [t for t in sources if value.name.lower() in schema[t.name.lower()][0]
              and (not value.table or value.table.lower() == t.alias_or_name.lower())]
    if len(owners) != 1:
        return {}
    table = owners[0]
    def project(column):
        out = tree.copy()
        out.set('expressions', [exp.alias_(column.copy(), 'ref_value')])
        return out
    # Preserve original output aliases referenced by ORDER BY by leaving ordered queries alone.
    if tree.args.get('order') or tree.args.get('limit'):
        return {}
    output = {'prior_display': (table.name+'.'+value.name, project(value))}
    keys = schema[table.name.lower()][1]
    if len(keys) == 1 and not tree.args.get('distinct'):
        key = exp.column(keys[0], table=table.alias_or_name, quoted=True)
        output['prior_entities'] = (table.name+'.'+keys[0], project(key))
    return output

def expand(sql, refs):
    if not any(re.search(r'\b'+key+r'\b',sql,re.I) for key in MARKERS):
        return sql, []
    try:
        tree = parse_one(sql,read='sqlite')
    except errors.SqlglotError:
        return sql, []
    used = []
    for t in list(tree.find_all(exp.Table)):
        name = t.name.lower()
        if name in refs:
            used.append(name)
            t.replace(refs[name][1].copy().subquery(alias=t.alias_or_name))
    return tree.sql(dialect='sqlite'), used
