"""Verifiable-evidence extraction from a structured schema-linking CoT.

The CoT (INTENT -> LINKING -> PROJECTION -> SQL) turns an opaque SQL into a set of CLAIMS. We parse
those claims and VERIFY each against grounded facts (schema existence, value domains, the SQL itself,
cross-candidate consensus, prior-turn state) -- deterministically, never by re-asking the model. Each
check is a candidate-level evidence feature to feed the selection energy / global decoder.

Key signal: reasoning<->SQL FAITHFULNESS -- a candidate whose SQL does not implement its own stated
intent/linking/projection is internally inconsistent, hence less trustworthy. This is orthogonal to
execution-denotation self-consistency.
"""
import re

_SECT = ('intent', 'linking', 'projection', 'sql')


def parse_cot(resp, sch):
    """-> {intent_op, claimed_cols(set of schema cols named in LINKING), proj_star(bool|None)}."""
    resp = resp or ''
    # split into the 4 labelled sections
    sec = {}
    for i, name in enumerate(_SECT):
        m = re.search(rf'(?is)(?:^|\n)\s*(?:{i+1}\.|\**\s*{name}\b)\s*[:\-\)]*\s*(.*?)'
                      rf'(?=\n\s*(?:{i+2}\.|\**\s*{_SECT[i+1]}\b)|\Z)' if i + 1 < len(_SECT)
                      else rf'(?is)(?:^|\n)\s*(?:4\.|\**\s*sql\b)\s*[:\-\)]*\s*(.*)', resp)
        sec[name] = (m.group(1) if m else '')
    it = sec['intent'].lower()
    if re.search(r'how many|number of|count', it):
        op = 'COUNT'
    elif re.search(r'average|\bmean\b|\bsum\b|\bmax\b|\bmin\b|highest|lowest|most|least|maximum|minimum', it):
        op = 'AGG'
    elif re.search(r'\border|sort|rank|top \d|largest|smallest', it):
        op = 'ORDER'
    else:
        op = 'LIST'
    # claimed columns = schema column names appearing in the LINKING section
    link = sec['linking'].lower()
    cols = sch.get('cols', set())
    named = set()
    for c in cols:
        cl = c.lower()
        toks = re.sub(r'([a-z])([A-Z])', r'\1 \2', c).lower()
        if re.search(rf'\b{re.escape(cl)}\b', link) or (len(cl) > 3 and cl in link) \
           or all(t in link for t in toks.split() if len(t) > 2):
            named.add(cl)
    pj = sec['projection'].lower()
    if re.search(r'whole row|all columns|all information|entire row|every column|select \*|all the columns', pj):
        star = True
    elif re.search(r'specific|only the|just the|single column|the .* column', pj):
        star = False
    else:
        star = None
    return {'intent_op': op, 'claimed_cols': named, 'proj_star': star}


def features(parse, st):
    """Verifiable evidence for ONE candidate (parse = its CoT claims; st = its executed state)."""
    sql_cols = set(x.lower() for x in st.sel_cols) | {p[0].lower() for p in st.predicates if p[0]}
    cc = parse['claimed_cols']
    f = {}
    # reasoning<->SQL faithfulness (the new orthogonal signal)
    f['link_faithful'] = (len(cc & sql_cols) / len(cc)) if cc else 1.0     # SQL uses the cols it claimed
    sql_star = st.has_star and st.agg is None                              # count(*)'s * is NOT whole-row
    f['proj_faithful'] = 1.0 if parse['proj_star'] is None else float(parse['proj_star'] == sql_star)
    op = parse['intent_op']
    if op == 'COUNT':
        f['intent_faithful'] = float(st.agg == 'COUNT')
    elif op == 'AGG':
        f['intent_faithful'] = float(st.agg is not None)
    elif op == 'ORDER':
        f['intent_faithful'] = float(st.order_by if hasattr(st, 'order_by') else 0)
    else:
        f['intent_faithful'] = float(st.agg is None)                       # LIST -> no aggregate
    f['n_claimed_cols'] = len(cc)
    return f


def consensus(parses):
    """Cross-candidate agreement on the CLAIMED linking (schema-grounded, finer than denotation)."""
    from collections import Counter
    keys = [frozenset(p['claimed_cols']) for p in parses]
    cnt = Counter(k for k in keys if k)
    op = Counter(p['intent_op'] for p in parses)
    return [{'claim_consensus': cnt[keys[i]] if keys[i] else 0,
             'intent_consensus': op[parses[i]['intent_op']]} for i in range(len(parses))]
