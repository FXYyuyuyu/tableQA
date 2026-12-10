"""Conservative scope-aware measurement. Never executes or rewrites a candidate."""
import json
import re
from collections import Counter

import sqlglot
from sqlglot import exp


def conjunctions(node):
    if isinstance(node, exp.And):
        return conjunctions(node.left) + conjunctions(node.right)
    if isinstance(node, exp.Paren):
        return conjunctions(node.this)
    return [node] if node is not None else []


def canonicalize(sql, fields, declared_fks):
    try:
        tree = sqlglot.parse_one(sql, read='sqlite') if sql else None
    except sqlglot.errors.SqlglotError:
        tree = None
    if tree is None:
        return dict(safe=False, reasons=['parse_or_empty'], scopes=[], conditions=[])
    selects = list(tree.find_all(exp.Select))
    if isinstance(tree, exp.Select) and (not selects or selects[0] is not tree):
        selects.insert(0, tree)
    ids = {id(s): i for i, s in enumerate(selects)}
    contexts = {}
    reasons = set()
    if not isinstance(tree, exp.Select):
        reasons.add('set_root_requires_separate_alignment')
    for s in selects:
        supported={'expressions','from_','joins','where','group','having','order','limit','offset','distinct'}
        if any(value and key not in supported for key,value in s.args.items()):
            reasons.add('additional_select_clause')
        if any(isinstance(p, exp.Star) or (isinstance(p, exp.Column) and p.is_star) for p in s.expressions):
            reasons.add('unexpanded_projection_star')
        local = [t for t in s.find_all(exp.Table) if t.find_ancestor(exp.Select) is s]
        aliases = {t.alias_or_name.lower(): t.name.lower() for t in local}
        if any(v > 1 for v in Counter(aliases.values()).values()):
            reasons.add('self_join')
        if any(t not in fields for t in aliases.values()):
            reasons.add('unknown_or_cte_source')
        source = s.args.get('from_')
        joins = s.args.get('joins') or []
        if (source and not isinstance(source.this, exp.Table)) or any(not isinstance(j.this, exp.Table) for j in joins):
            reasons.add('derived_source')
        if any(j.args.get('side') or j.args.get('method') or j.args.get('using') or str(j.args.get('kind') or '').upper() not in ('', 'INNER', 'CROSS') for j in joins):
            reasons.add('non_simple_inner_join')
        contexts[id(s)] = aliases
    unresolved = []
    correlated = 0
    for s in selects:
        local = contexts[id(s)]
        projection_aliases = {p.alias.lower() for p in s.expressions if p.alias}
        columns = [c for c in s.find_all(exp.Column) if c.find_ancestor(exp.Select) is s]
        for c in columns:
            name, qualifier = c.name.lower(), c.table.lower()
            owner = None
            level = 0
            node = s
            while node is not None:
                aliases = contexts.get(id(node), {})
                if qualifier:
                    if qualifier in aliases:
                        tab = aliases[qualifier]
                        if name == '*' or name in fields.get(tab, set()):
                            owner = tab
                        break
                else:
                    choices = [tab for tab in aliases.values() if name in fields.get(tab, set())]
                    if len(choices) == 1:
                        owner = choices[0]
                        break
                    if len(choices) > 1:
                        break
                    if level == 0 and name in projection_aliases:
                        break
                node = node.find_ancestor(exp.Select)
                level += 1
            if owner is None:
                if name != '*':
                    unresolved.append(dict(scope=ids[id(s)], column=c.sql()))
                continue
            correlated += level > 0
            c.set('table', exp.to_identifier(('__outer'+str(level)+'__' if level else '')+owner))
            c.set('this', exp.to_identifier(name))
    if unresolved:
        reasons.add('unresolved_column_or_projection_alias')
    # Self joins/derived sources retain aliases so they are never collapsed falsely.
    if not reasons:
        for t in tree.find_all(exp.Table):
            t.set('alias', None)
    fks = {tuple(sorted((a+'.'+c, b+'.'+p))) for a, c, b, p in declared_fks}
    render = lambda x: x.sql(dialect='sqlite', normalize=True) if x is not None else None
    scopes, conditions = [], []
    for s in selects:
        sid = ids[id(s)]
        joins = s.args.get('joins') or []
        simple = all(not j.args.get('side') and not j.args.get('method') and not j.args.get('using') and str(j.args.get('kind') or '').upper() in ('', 'INNER', 'CROSS') for j in joins)
        where = s.args.get('where')
        predicates = conjunctions(where.this if where else None)
        if simple:
            for j in joins:
                predicates.extend(conjunctions(j.args.get('on')))
        edges, residual = [], []
        for p in predicates:
            key = None
            if isinstance(p, exp.EQ) and isinstance(p.left, exp.Column) and isinstance(p.right, exp.Column):
                key = tuple(sorted((render(p.left), render(p.right))))
            if key in fks:
                edges.append(key)
            else:
                residual.append(render(p))
        scopes.append(dict(scope=sid, tables=sorted(contexts[id(s)].values()), inner_fk_edges=sorted(edges),
            conditions=sorted(residual), projection=[render(p.this if isinstance(p, exp.Alias) else p) for p in s.expressions],
            group=render(s.args.get('group')), having=render(s.args.get('having')), order=render(s.args.get('order')),
            limit=render(s.args.get('limit')), offset=render(s.args.get('offset')), distinct=bool(s.args.get('distinct')),
            non_inner_joins=[] if simple else [render(j) for j in joins]))
        for p in conjunctions(where.this if where else None):
            literals = [str(l.this) for l in p.find_all(exp.Literal) if l.find_ancestor(exp.Select) is s]
            conditions.append(dict(scope=sid, predicate=render(p), columns=sorted({render(c) for c in p.find_all(exp.Column) if c.find_ancestor(exp.Select) is s}),
                literals=literals, nested=any(True for _ in p.find_all(exp.Select))))
    # The tree root distinguishes UNION/INTERSECT/EXCEPT and preserves their order.
    set_ops = [(type(n).__name__, bool(n.args.get('distinct'))) for n in tree.walk() if isinstance(n, exp.SetOperation)]
    fingerprint = json.dumps(dict(root=type(tree).__name__, set_ops=set_ops, scopes=scopes), sort_keys=True)
    return dict(safe=not reasons, reasons=sorted(reasons), root_type=type(tree).__name__, scopes=scopes, conditions=conditions,
                correlated_columns=correlated, unresolved=unresolved, fingerprint=fingerprint)


def mentioned(value, question):
    value = value.strip('%_').strip().casefold()
    q = re.sub(r'\s+', ' ', question.casefold())
    if not value:
        return False
    return bool(re.search(r'(?<![\w])'+re.escape(value)+r'(?![\w])', q))


def evidence(features, question, previous_questions):
    out = []
    previous = ' '.join(previous_questions)
    for c in features['conditions']:
        values = [dict(value=v, current=mentioned(v, question), previous=mentioned(v, previous)) for v in c['literals']]
        out.append(dict(**c, literal_sources=values))
    flags = dict(canonical_safe=features['safe'], multi_relation=any(len(s['tables']) > 1 for s in features['scopes']),
        correlated_subquery=features.get('correlated_columns', 0) > 0,
        nested_query=len(features['scopes']) > 1,
        has_current_literal=any(v['current'] for c in out for v in c['literal_sources']),
        has_history_only_literal=any(v['previous'] and not v['current'] for c in out for v in c['literal_sources']),
        has_unconfirmed_literal=any(not v['current'] and not v['previous'] for c in out for v in c['literal_sources']),
        has_group=any(s['group'] is not None for s in features['scopes']),
        has_limit=any(s['limit'] is not None for s in features['scopes']))
    return dict(conditions=out, flags=flags)
