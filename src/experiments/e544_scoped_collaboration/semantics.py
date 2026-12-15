"""Source-grounded proposals, a private change boundary, and an abstaining verifier."""

import re

from evidence543 import (CARRY, REWRITE, bound, exp, execute, has_binding, key,
                         source_cards, user_text)
from edits import canonical_words, display_wording, simple_filters
from checks import phrase
from e477_components import predicates

REFERENCE = re.compile(r"\b(?:those|these|their|its|them|which ones|ones|same|"
                       r"this (?:list|group|set)|that (?:list|group|set)|of which)\b", re.I)
APPEND = re.compile(r"\b(?:also|as well|add\b|include\b|narrow|filter (?:this|those)|"
                    r"which ones|among|only those|of these|of those)\b", re.I)
REPLACE = re.compile(r"\b(?:instead|replace|switch from|rather than|change .{1,55} to)\b", re.I)
REMOVE = re.compile(r"\b(?:regardless of|ignore the|remove the|drop the|any age|no longer)\b", re.I)
RESET = re.compile(r"\b(?:new question|different question|start over|"
                   r"now (?:list|show|give) (?:me )?all)\b", re.I)
ORDER_CHANGE = re.compile(r"\b(?:sort|order|rank|highest|lowest|most|least|top|bottom)\b", re.I)
EXPLICIT_FILTER = re.compile(r"\b(?:where|have|has|from|whose|located|with|in)\b", re.I)
VARIANT = re.compile(r"\b(?:what about|how about|and for|and what about|what if)\b",re.I)


def rewrite(response):
    out = REWRITE.search(response.rsplit('</think>', 1)[-1])
    return out.group(1)[:250] if out else ''


def identify(question, kind, has_history):
    q = user_text(question)
    if not has_history or RESET.search(q):
        return 'RESET', 'new task'
    if REMOVE.search(q):
        return 'REMOVE', REMOVE.search(q).group()
    if REPLACE.search(q):
        return 'REPLACE', REPLACE.search(q).group()
    if kind == 'display':
        display = display_wording(q)
        if display:
            return display[0].upper(), display[1]
    if REFERENCE.search(q) and kind == 'value' and EXPLICIT_FILTER.search(q):
        return 'ADD', REFERENCE.search(q).group()
    if CARRY.search(q):
        return 'KEEP', CARRY.search(q).group()
    if APPEND.search(q) and kind in ('display', 'value'):
        return 'ADD', APPEND.search(q).group()
    if kind == 'operation' and REFERENCE.search(q) and ORDER_CHANGE.search(q):
        return 'REPLACE', ORDER_CHANGE.search(q).group()
    return 'UNKNOWN', ''


def noun_anchor(q, restated, previous, table, quote):
    """Require a shared phrase or a resolvable table noun and actual user phrasing."""
    parts = [w for w in canonical_words(table) if len(w) >= 3]
    if not parts or not phrase(restated, quote):
        return None
    for word in parts:
        if phrase(restated, word) and (phrase(q, word) or
                                       REFERENCE.search(q) and phrase(previous, word)):
            return word
    return None


def object_key(item):
    return item['kind'], ' '.join(canonical_words(item['quote']))


def prior_variant(ds,db,previous,now):
    for old in previous:
        tree=bound(ds,db,old['sql'])
        if tree is None or execute(ds,db,old['sql'])[0] not in ('ok','empty'):
            continue
        if now['kind']=='value' and any(p.key=='eq'
                and key(p.left) in now['fields']
                and str(p.right.this).casefold()!=now['value'].casefold()
                for _,p in simple_filters(tree)):
            return True
        order=tree.args.get('order')
        if now['kind']=='operation' and now['operation']=='order' and order and any(
                key(x.this) in now['fields'] and bool(x.args.get('desc'))!=(now['value']=='descending')
                for x in order.expressions):
            return True
    return False


def prepare_turn(ds, db, questions, turn, donors, previous_donors=()):
    q = user_text(questions[turn])
    previous = user_text(questions[turn-1]) if turn else ''
    one, seven = donors
    raw = [source_cards(ds, db, d['sql'], questions[turn], turn, role, d['response'])
           for d,role in zip(donors, ('P1','P7'))]
    both = {}
    for cards in raw:
        for card in cards:
            both.setdefault(object_key(card), set()).add(tuple(card['fields']))
    objects = []
    for card in [*raw[0], *raw[1]]:
        idx = object_key(card)
        if len(both[idx]) != 1 or any(object_key(c)==idx for c in objects):
            continue
        objects.append(card)
    order = dict(value=0, display=1, operation=2)
    objects.sort(key=lambda c: (order[c['kind']], -len(c['quote']), c['fields']))
    eligible = []
    for card in objects:
        op, cue = identify(questions[turn], card['kind'], bool(turn))
        corroborated=bool(turn and (VARIANT.search(q) or op=='REPLACE')
                          and prior_variant(ds,db,previous_donors,card))
        if op=='UNKNOWN' and corroborated:
            op,cue='REPLACE',VARIANT.search(q).group()
        # Removal needs a distinct negative witness. An old positive equality
        # or a displayed field is insufficient. UNKNOWN also abstains.
        if op not in ('ADD','REPLACE','KEEP','RESET') or (op=='RESET' and not turn):
            continue
        if op == 'KEEP' and card['kind'] == 'display':
            continue
        if op == 'REPLACE' and card['kind'] == 'value' and not corroborated:
            continue  # Cannot identify the field that the user displaces.
        eligible.append((card,op,cue))
    if not eligible:
        return None
    interpretation = rewrite(seven['response'])
    seven_tree = bound(ds, db, seven['sql'])
    tables = {t.name.casefold() for t in seven_tree.find_all(exp.Table)} if seven_tree is not None else set()
    comparable = []
    for item,op,cue in eligible:
        proposal = None
        p1 = next((c for c in raw[0] if object_key(c)==object_key(item)),None)
        table = item['fields'][0].split('.')[0].strip('"')
        if p1 and table in tables and interpretation:
            anchor = noun_anchor(q,interpretation,previous,table,item['quote'])
            if anchor:
                previous_quote = previous if REFERENCE.search(q) and phrase(previous,anchor) else ''
                # P7 provides the desired semantic use only when its usable
                # output/state actually assigns the item to that role.
                same_use = any(c['kind']==item['kind'] and phrase(c['quote'],item['quote']) for c in raw[1])
                # A current restriction may appear in P7's rewrite without a
                # valid physical realization. Exact noun and quoted occurrence
                # need a supporting connective in its rewrite in that case.
                if same_use or item['kind']=='value' and EXPLICIT_FILTER.search(interpretation):
                    proposal = dict(source='P7', quote=item['quote'], interpretation=interpretation,
                                    target=anchor, previous_quote=previous_quote)
        comparable.append((item,op,cue,proposal,p1))
    # Prioritize a true two-provenance packet, without using any label.
    item, op, cue, intent, binding = next((x for x in comparable if x[3]),comparable[0])
    obj = dict(object=item['quote'], location=item['kind'], operation=op, cue=cue,
               turn=turn+1, quote=item['quote'], permitted_fields=item['fields'],
               evidence=item, p7_intent=intent, p1_binding=binding)
    if intent and binding:
        # Co-presence in both SQLs is not a complementary semantic ingredient.
        obj['distinct_sources'] = not any(
            c['kind']==binding['kind'] and c['fields']==binding['fields'] and c['value']==binding['value']
            for c in raw[1])
    return obj


def retained(ds, db, sql, spec):
    if spec['operation'] == 'RESET':
        return {}
    tree = bound(ds,db,sql)
    if tree is None or execute(ds,db,sql)[0] not in ('ok','empty'):
        return {}
    # Only a literal top-level AND component can serve as a check. Keeping
    # part of an OR/subquery would silently alter its meaning.
    where = predicates(tree)
    simple = simple_filters(tree)
    out = {}
    if len(where) == len(simple):
        allowed = set(spec['permitted_fields'])
        cond = [key(p) for _,p in simple if key(p.left) not in allowed]
        if cond:
            out['where'] = cond
    if spec['location']=='display' and spec['operation']=='ADD':
        if all(not x.unalias().is_star for x in tree.expressions):
            out['display'] = [key(x.unalias()) for x in tree.expressions]
        if tree.args.get('group'):
            out['group'] = key(tree.args['group'])
    return out


def verdict(ds,db,sql,spec,fences):
    tree = bound(ds,db,sql)
    if tree is None:
        return 'unknown', None
    achieved = has_binding(ds,db,sql,spec['evidence'])
    if not fences:
        return ('satisfy' if achieved else 'miss'), []
    # We can confirm violations only in comparable physical scopes.
    parts = {'where':{key(x) for x in predicates(tree)},
             'display':{key(x.unalias()) for x in tree.expressions},
             'group':{key(tree.args.get('group'))}}
    lost = [x for k,v in fences.items() for x in ([v] if isinstance(v,str) else v) if x not in parts[k]]
    return ('satisfy' if achieved else 'miss'), lost
