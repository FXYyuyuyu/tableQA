"""Replay a grounded projection edit on preceding SQL interpretations."""
import itertools
import json
import re
import subprocess
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = next(HERE.parent.glob('e498_*'))
sys.path.insert(0, str(BASE))
from evaluate import GroupKFold, stats, summarize
from build import exp, parse, perturbed, read, schema, signature, sources, sqlglot
from experiment import named, tokens

ADD = re.compile(r'\b(also|as well|too|in addition|include|along with)\b', re.I)
REFER = re.compile(r'\b(their|its|his|her|those|these|them|that|this|corresponding|instead)\b', re.I)
OTHER = re.compile(r'\b(who|whose|where|when|which (?:were|are|have)|with more|without|how many|number of|average|sum|total|highest|lowest|first \d+|order(?:ed)? by|sort(?:ed)?|greater|less than|only those|except|excluding|before|after|each|every|per)\b|\d', re.I)
ARMS = ('field', 'one_parent', 'consensus', 'synthesis', 'complete_pool', 'complete_synthesis', 'exact_field', 'matched_field')


def base_slots(ds, split, rows):
    train = read(BASE / f'features_train_{ds}.json')
    if split == 'train':
        matrices = {}
        for fit, test in GroupKFold(5).split(train, groups=[r['db'] for r in train]):
            matrix = stats([train[i] for i in fit])[0]
            matrices.update({train[i]['db']: matrix for i in test})
    else:
        dbs = {r['db'] for r in rows}
        matrix = stats([r for r in train if r['db'] not in dbs])[0]
        matrices = dict.fromkeys(dbs, matrix)
    for r in rows:
        slot = r['anchor']
        j, groups = r['bi'], r['g']
        if slot is None and r['tid'] and j >= 0 and len(groups[j]['slots']) == len(groups[0]['slots']):
            matrix = matrices[r['db']]
            scores = [len(g['slots']) - sum(matrix[a,b] for a,b in itertools.combinations(g['slots'], 2)) for g in groups]
            best = max(range(len(scores)), key=scores.__getitem__)
            if scores[best] > scores[j] + 1e-8:
                slot = groups[best]['slots'][0]
        yield slot


@lru_cache(1024)
def observed(ds, db, sql):
    original = signature(ds, db, sql)
    if original is None or not original[1]:
        return None
    shadow = perturbed(ds, db, sql)
    if shadow is not None:
        return original[:2], shadow


def apply_edit(ds, db, prior, fields, add):
    try:
        node = sqlglot.parse_one(prior, read='sqlite')
    except (ValueError, sqlglot.errors.SqlglotError):
        return
    if not isinstance(node, exp.Select) or len(list(node.find_all(exp.Select))) != 1:
        return
    if any(node.args.get(k) for k in ('group','having','with','with_','distinct','offset','windows')) or node.find(exp.AggFunc) or node.find(exp.Window):
        return
    if node.args.get('limit') and not node.args.get('order'):
        return
    order = node.args.get('order')
    if order and (any(x.is_int for x in order.find_all(exp.Literal)) or
                  any(c.name.lower() in {p.alias.lower() for p in node.expressions if p.alias} for c in order.find_all(exp.Column))):
        return
    tables = list(node.find_all(exp.Table))
    aliases = {t.name.lower(): t.alias_or_name for t in tables}
    if len(aliases) != len(tables):
        return
    old = parse(ds, db, prior)
    if add and not old:
        return
    output = list(node.expressions) if add else []
    for field in fields:
        table, col = field.split('.', 1)
        if table not in aliases or col not in schema(ds, db).get(table, ()):
            return
        if not add or field not in old[1]:
            output.append(exp.column(col, table=aliases[table], quoted=True))
    if add and len(output) == len(node.expressions):
        return
    node.set('expressions', output)
    return node.sql(dialect='sqlite')


# A closed grammar consumes the entire request. Relative clauses or unmatched
# attributes cannot silently turn into projected columns.
REQUEST = re.compile(
    r"(?:(?:and|now|then) )?(?:(?:what (?:are|were|is|was)|(?:can you )?(?:show|give|tell)(?: me)?|list|how about) )?"
    r"(?:their|its|his|her) (?P<direct>[a-z ,]+)"
    r"|(?:(?:and|now) )?(?:(?:what (?:are|were|is|was)|show me) )?(?:the )?"
    r"(?P<possessed>[a-z ,]+) of (?:their|its|his|her) (?P<entity>[a-z ]+)"
)


def grounded_request(q, columns):
    text = re.sub(r"\s+", " ", q.lower().strip(" .?!")).strip()
    match = REQUEST.fullmatch(text)
    if not match:
        return
    pieces = re.split(r"\s*,\s*(?:and )?|\s+and\s+", match['direct'] or match['possessed'])
    if not all(pieces):
        return
    target = []
    for piece in pieces:
        words = tokens(piece)
        options = set()
        for field in columns:
            table, col = field.split('.', 1)
            if match['entity'] and tokens(match['entity']) != tokens(table):
                continue
            if words == tokens(col) or words == (tokens(col) - tokens(table)):
                options.add(field)
        if len(options) != 1:
            return
        target.append(options.pop())
    if len(set(target)) == len(target):
        return tuple(target)


def complete_edit(ds, db, q, current, incumbent, parents):
    if not parents or not REQUEST.fullmatch(re.sub(r"\s+", " ", q.lower().strip(" .?!")).strip()):
        return None
    projections = {s:parse(ds, db, s) for s in dict.fromkeys([incumbent, *current])}
    fields = {f for p in projections.values() if p for f in p[1]}
    target = grounded_request(q, fields)
    if not target:
        return None
    exact = [s for s,p in projections.items() if p and p[1] == target]
    field_pick = incumbent if incumbent in exact or not exact else max(exact,key=current.count)
    edits = [apply_edit(ds, db, p, target, False) for p in parents]
    observations = [observed(ds, db, e) if e else None for e in edits]
    if not observations[0] or not all(o == observations[0] for o in observations):
        return None, None, field_pick
    matching = [s for s,p in projections.items() if p and p[1] == target and observed(ds, db, s) == observations[0]]
    if incumbent in matching:
        winner = incumbent
    else:
        winner = max(matching,key=current.count) if matching else None
    return winner, edits[0], field_pick


def propose(ds, db, q, current, incumbent, parents):
    choices = dict.fromkeys(ARMS, incumbent)
    diagnostics = Counter()
    complete = complete_edit(ds, db, q, current, incumbent, parents)
    if complete:
        winner, child, field_pick = complete
        choices['exact_field'] = field_pick
        if child:
            diagnostics['complete_verified'] = 1
            choices['matched_field'] = field_pick
            choices['complete_pool'] = winner or incumbent
            choices['complete_synthesis'] = winner or child
    add = bool(ADD.search(q))
    if OTHER.search(q) or not (add or REFER.search(q)) or not parents:
        return choices, diagnostics, {}
    diagnostics['cue'] = 1
    fields = {}
    for sql in dict.fromkeys([incumbent, *current]):
        parsed = parse(ds, db, sql)
        if parsed:
            fields[sql] = parsed[1]
    # Select maximal sets of explicitly named fields. Ambiguous bindings abstain.
    nominations = {tuple(f for f in cols if named(f,q)) for cols in fields.values()}
    maximal = [f for f in nominations if f and not any(set(f) < set(g) for g in nominations)]
    if len(maximal) != 1:
        return choices, diagnostics, {}
    target = maximal[0]
    diagnostics['bound'] = 1
    compatible = [sql for sql, cols in fields.items() if (set(target) <= set(cols) if add else cols == target)]
    if incumbent not in compatible and len(compatible) == 1:
        choices['field'] = compatible[0]
    edits = [apply_edit(ds, db, p, target, add) for p in parents]
    results = [observed(ds, db, s) if s else None for s in edits]
    if results[0] is None:
        return choices, diagnostics, {}
    diagnostics['first_executable'] = 1
    matches = [s for s in compatible if observed(ds, db, s) == results[0]]
    # Preserve the incumbent on observational ties, including equivalent SQL spellings.
    if incumbent in matches:
        winner = incumbent
    elif matches:
        winner = max(matches, key=current.count)
    else:
        winner = None
    if winner:
        choices['one_parent'] = winner
    agreement = all(v == results[0] for v in results)
    if agreement:
        diagnostics['parents_agree'] = 1
        diagnostics['two_parents_agree'] = int(len(parents) == 2)
        if winner:
            choices['consensus'] = winner
            choices['synthesis'] = winner
        else:
            choices['synthesis'] = edits[0]
            diagnostics['synthesized'] = 1
    return choices, diagnostics, dict(operation='append' if add else 'replace', fields=target,
                                       parents=parents, edited=edits, agree=agreement)


def run(ds, split):
    rows = read(BASE / f'features_{split}_{ds}.json')
    _, baseline, pool, meta = sources(ds, split)
    assert len(rows) == len(baseline) == len(pool) == len(meta)
    records, events, jobs = [], [], set()
    totals = Counter()
    for i, (r, b, p, m, slot) in enumerate(zip(rows, baseline, pool, meta, base_slots(ds, split, rows))):
        assert all((str(x['did']), x['tid']) == (str(r['did']), r['tid']) for x in (b,p,m))
        current, db = p['sqls'], r['db']
        inc = b['sql'] if slot is None else current[slot]
        y = r['base'] if slot is None else r['flags'][slot]
        q = m['q'].rsplit('|', 1)[-1]
        choices = dict.fromkeys(ARMS, inc)
        details = {}
        if r['tid']:
            prev = rows[i-1]
            assert (prev['did'], prev['db'], prev['tid']+1) == (r['did'], db, r['tid'])
            parents = [pool[i-1]['sqls'][g['slots'][0]] for g in prev['g'][:2]]
            choices, counts, details = propose(ds, db, q, current, inc, parents)
            totals.update(counts)
        record = dict(did=r['did'], db=db, tid=r['tid'], base=y, original=r['base'])
        for a, sql in choices.items():
            if sql == inc:
                record[a] = y
            elif sql in current:
                record[a] = r['flags'][current.index(sql)]
            else:
                job = (split, ds, db, sql, m['gold'])
                jobs.add(job)
                record[a] = job
        if any(s != inc for s in choices.values()):
            events.append(dict(i=i, question=q, incumbent=inc, changes={a:s for a,s in choices.items() if s!=inc}, **details))
        records.append(record)
    if jobs:
        jobfile = HERE / f'jobs_{split}_{ds}.json'
        jobfile.write_text(json.dumps(sorted(jobs)))
        subprocess.run([sys.executable,str(BASE/'grade_six.py'),str(jobfile)],check=True)
        labels = {tuple(k): v['ts'] for k,v in read(jobfile.with_suffix('.labels'))}
        for r in records:
            for a in ARMS:
                if isinstance(r[a],tuple):
                    r[a] = labels[r[a]]
    baseline_check = summarize([dict(db=r['db'],did=r['did'],tid=r['tid'],base=r['original'],combined=r['base']) for r in records])
    archive = read(BASE / f'result_{ds}.json')['dev' if split=='dev' else 'oof']['combined']
    assert baseline_check['combined'] == archive
    for e in events:
        e['scores'] = records[e['i']]
    result = dict(turns=len(rows), followups=sum(bool(r['tid']) for r in rows), dialogs=sum(not r['tid'] for r in rows),
                  counts=totals, switches={a:sum(a in e['changes'] for e in events) for a in ARMS},
                  paired={a:v for a,v in summarize(records).items() if a in ARMS}, events=events)
    (HERE / f'{split}_{ds}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(split, ds, {k:v for k,v in result.items() if k!='events'}, flush=True)

if __name__ == '__main__':
    run(*sys.argv[1:])
