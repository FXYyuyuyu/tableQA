"""Extract short observations from native outputs, without a second model request."""
from collections import defaultdict
import re

from e477_components import catalog
from edits import canonical_words, display_wording, known_value, latest, simple_filters
from checks import bound, execute, exp, key, phrase

CARRY = re.compile(r'\b(?:among (?:these|those|them)|of (?:these|those|them)|'
                   r'(?:this|that|the same) (?:list|group|set)|for each of (?:these|those|them)|'
                   r'from (?:these|those|the previous)|keep (?:the |those )?(?:same|previous))\b', re.I)
RESET = re.compile(r'\b(?:instead|replace|different|without|excluding|except|ignore|'
                   r'forget|regardless|no longer|start over|across all|any other|remove)\b', re.I)
OUTPUT = re.compile(r'\b(?:show|display|list|return|give|provide|include|what (?:are|is))\b', re.I)
COUNT = re.compile(r'\b(?:how many|number of|count of|count the)\b', re.I)
ORDER = re.compile(r'\b(?:sort|order|ordered|ascending|descending|alphabetical|highest|'
                   r'lowest|most|fewest|top|bottom)\b', re.I)
REWRITE = re.compile(r'^\s*SELF[- ]CONTAINED(?:\s+QUESTION)?\s*:\s*(.+)$', re.I | re.M)
GENERIC = {'id', 'name', 'number', 'type', 'code', 'date', 'value', 'year', 'title',
           'description', 'status', 'count', 'time', 'result', 'field'}


def user_text(question):
    # In CoSQL a user-confirmed system clarification is made explicit here.
    # latest() also selects an explicit user correction over the proposed wording.
    return latest(question)[0]


def quoted(text, value):
    words = re.findall(r'[a-z0-9]+', value.casefold())
    if not words:
        return None
    pattern = r'(?<!\w)' + r'[\W_]+'.join(map(re.escape, words)) + r'(?:s)?(?!\w)'
    match = re.search(pattern, text, re.I)
    return match.group() if match else None


def card(kind, value, fields, quote, turn, source, operation):
    return dict(kind=kind, value=value, fields=fields, quote=quote, turn=turn,
                source=source, operation=operation)


def source_cards(ds, db, sql, question, turn, role, response=''):
    text = user_text(question)
    tree = bound(ds, db, sql)
    if tree is None or execute(ds, db, sql)[0] not in ('ok', 'empty'):
        return []
    items = []
    for _, term in simple_filters(tree):
        col, val = term.left, term.right
        components = canonical_words(val.this)
        quote = quoted(text, val.this) if val.is_string and len(''.join(components)) >= 3 else None
        if (term.key == 'eq' and quote and phrase(text, val.this)
                and known_value(ds, db, col.table, col.name, val.this)):
            items.append(card('value', val.this, [key(col)], quote, turn, role, '='))
    rewrite_match = REWRITE.search(response.rsplit('</think>', 1)[-1])
    rewrite = rewrite_match.group(1) if rewrite_match else ''
    if OUTPUT.search(text):
        for item in tree.expressions:
            col = item.unalias()
            if not isinstance(col, exp.Column) or col.is_star or col.name.casefold() in GENERIC:
                continue
            quote = quoted(text, col.name)
            if quote and (role != 'P7' or phrase(rewrite, quote)):
                items.append(card('display', 'output field', [key(col)], quote, turn, role, 'display'))
    # Operation evidence requires a named argument and cannot outrank a value binding.
    for item in tree.expressions:
        result = item.unalias()
        if isinstance(result, exp.Count) and COUNT.search(text):
            argument = result.this
            distinct = isinstance(argument, exp.Distinct)
            arg = argument.expressions[0] if distinct and len(argument.expressions) == 1 else argument
            if isinstance(arg, exp.Column) and not arg.is_star:
                quote = quoted(text, arg.name)
                if quote and arg.name.casefold() not in GENERIC:
                    items.append(card('operation', 'count distinct' if distinct else 'count',
                                      [key(arg)], quote, turn, role, 'count'))
    order = tree.args.get('order')
    if order is not None and ORDER.search(text):
        for item in order.expressions:
            col = item.this
            if isinstance(col, exp.Column) and not col.is_star and col.name.casefold() not in GENERIC:
                quote = quoted(text, col.name)
                if quote:
                    items.append(card('operation', 'descending' if item.args.get('desc') else 'ascending',
                                      [key(col)], quote, turn, role, 'order'))
    return items


def identity(item):
    return item['kind'], tuple(item['fields']), str(item['value']).casefold(), item['operation']


def neutral_fields(ds, db, quote):
    normalized = canonical_words(quote)
    return sorted(f'{table.casefold()}.{column.casefold()}'
                  for table, columns in catalog(ds, db).items() for column in columns
                  if canonical_words(column) == normalized)[:3]


def has_binding(ds, db, sql, item):
    tree = bound(ds, db, sql)
    if tree is None:
        return False
    fields = set(item['fields'])
    if item['kind'] == 'value':
        return any(p.key == 'eq' and key(p.left) in fields
                   and str(p.right.this).casefold() == item['value'].casefold()
                   for _, p in simple_filters(tree))
    if item['kind'] == 'display':
        return any(key(x.unalias()) in fields for x in tree.expressions)
    if item['operation'] == 'order' and tree.args.get('order'):
        return any(key(x.this) in fields and bool(x.args.get('desc')) == (item['value'] == 'descending')
                   for x in tree.args['order'].expressions)
    if item['operation'] == 'count':
        return any(isinstance(x.unalias(), exp.Count)
                   and (item['value'] == 'count distinct') == isinstance(x.unalias().this, exp.Distinct)
                   and any(key(c) in fields for c in x.find_all(exp.Column))
                   for x in tree.expressions)
    return False


def single(items):
    # Multiple physical bindings for the same quoted phrase are ambiguous.
    # Neither field order nor the number of duplicate suggestions disambiguates them.
    groups = defaultdict(dict)
    for item in items:
        groups[(' '.join(canonical_words(item['quote'])), item['kind'])][identity(item)] = item
    permissible = [next(iter(group.values())) for group in groups.values() if len(group) == 1]
    order = {'value': 0, 'display': 1, 'operation': 2}
    return min(permissible, key=lambda x: (order[x['kind']], -len(x['quote']), identity(x)), default=None)


def current_packet(donors):
    return single(item for donor in donors for item in donor)


def historical_packet(question, own, donors, current):
    text = user_text(question)
    if RESET.search(text):
        return None
    carry = CARRY.search(text)
    change = display_wording(text)
    late_values = defaultdict(set)
    for group in current:
        for item in group:
            if item['kind'] == 'value':
                for field in item['fields']:
                    late_values[field].add(item['value'].casefold())
    local = {identity(i) for i in own}
    candidates = []
    for donor in donors:
        for item in donor:
            if identity(item) in local:
                continue
            conflicts = item['kind'] == 'value' and any(
                late_values[field] - {item['value'].casefold()} for field in item['fields'])
            if item['kind'] == 'value' and carry and not conflicts:
                candidates.append(dict(item, cue=carry.group()))
            if item['kind'] == 'display' and change and change[0] == 'add':
                candidates.append(dict(item, cue=change[1]))
    return single(candidates)


def control_card(ds, db, packet, own):
    matched = next((i for i in own if i['kind'] == packet['kind']
                    and i['turn'] == packet['turn'] and phrase(i['quote'], packet['quote'])), None)
    if matched:
        return render_card(dict(matched, cue=packet.get('cue')))
    result = render_card(dict(packet, value=packet['quote'],
                              fields=neutral_fields(ds, db, packet['quote'])))
    result['observation'] = 'surface wording and exact schema names'
    return result


def render_card(item):
    observation = {
        'value': 'value exists in column and was used in equality',
        'display': 'field appeared in an executable projection',
        'operation': 'named field used in an executable operation',
    }[item['kind']]
    result = dict(turn=item['turn'] + 1, quoted_words=item['quote'], aspect=item['kind'],
                  observation=observation, fields=item['fields'], value=item['value'])
    if item.get('cue'):
        result['current_cue'] = item['cue']
    return result
