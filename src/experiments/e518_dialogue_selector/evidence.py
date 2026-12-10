"""Build causal contrasts from e498's ranked execution clusters."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
import sqlite3
import sys
import time

H = Path(__file__).resolve().parent
sys.path.insert(0, str(next(H.parent.glob('e498_*'))))
from build import components, dbpath, perturbed, read, sources, sqlglot, exp


@lru_cache(256)
def connection(ds, db):
    return sqlite3.connect(dbpath(ds, db).resolve().as_uri() + '?mode=ro', uri=True)


@lru_cache(8192)
def result(ds, db, sql):
    con = connection(ds, db)
    end = time.monotonic() + 2
    con.set_progress_handler(lambda: int(time.monotonic() > end), 2000)
    try:
        cur = con.execute(sql)
        return [c[0] for c in cur.description], cur.fetchmany(2001)
    except sqlite3.Error:
        return [], []


def witness(left, right):
    # Include multiplicity. If all sampled values agree, avoid claiming a difference.
    uniq = list((Counter(left) - Counter(right)).elements())
    sample = uniq[:1] or left[:1]
    return ('exclusive example ' if uniq else 'example ') + str(sample)[:150]


def simple_text(sql):
    """Only translate a small, unambiguous single-table SELECT grammar."""
    try:
        tree = sqlglot.parse_one(sql, read='sqlite')
    except sqlglot.errors.SqlglotError:
        return
    if not isinstance(tree, exp.Select) or set(k for k,v in tree.args.items() if v) - {
            'expressions','from_','from','where','distinct'}:
        return
    tables = list(tree.find_all(exp.Table))
    if len(tables) != 1 or len(list(tree.find_all(exp.Select))) != 1:
        return
    items = [x.unalias() for x in tree.expressions]
    if not all(isinstance(x, (exp.Star, exp.Column)) for x in items):
        return
    fields = ', '.join('all fields' if x.is_star else x.name for x in items)
    where = tree.args.get('where')
    scope = 'all rows'
    if where:
        terms = list(where.this.flatten()) if isinstance(where.this, exp.And) else [where.this]
        ops = {exp.EQ:'equals', exp.NEQ:'differs from', exp.GT:'is above', exp.LT:'is below',
               exp.GTE:'is at least', exp.LTE:'is at most'}
        if not all(type(x) in ops and isinstance(x.this,exp.Column) and isinstance(x.expression,exp.Literal) for x in terms):
            return
        scope = 'rows where ' + ' and '.join(f'{x.this.name} {ops[type(x)]} {x.expression.sql()}' for x in terms)
    return f"Return {'distinct combinations of ' if tree.args.get('distinct') else ''}{fields} from {scope} in {tables[0].name}."


def explicit_request(row):
    """Require a named output or a specific condition, excluding bare entity references."""
    q = row['history'][-1].lower()
    if re.search(r'\bwho\b|\bwhich (?:one|of|has|have|is|are)\b',q):
        return False
    # A field mentioned only in a restriction (e.g. "who has ID 1510") is not requested.
    head = re.split(r"\b(?:where|with|whose|having|has|have|containing|written|directed|for|from)\b",q)[0]
    head = re.sub(r"\b(?:id|code|number)\s+(?:of\s+)?['\"]?\d+",'',head)
    fields = r'\b(?:names?|ids?|codes?|fields?|columns?|details?|information|descriptions?|numbers?|ages?|dates?|city|state|nationalities|weight|weigh|street)\b'
    if re.search(fields,head):
        return True
    return ('returned fields:' not in row['sides'][0] and
            bool(re.search(r'\b(?:before|after|above|below|less|more|equals?)\b',q)))


def translation(history,pair,margin,delta,examples):
    gloss = [simple_text(s) for s in pair]
    # Blunt entity requests such as "which airlines?" underspecify output fields.
    entity = re.search(r'\b(which|what)\s+(?:are\s+)?(?:the\s+)?\w+',history[-1],re.I) and not re.search(
        r'\b(name[s]?|id[s]?|code[s]?|field[s]?|column[s]?|detail[s]?|information|all fields)\b',history[-1],re.I)
    if set(delta)<={0,1} and (margin<=1 or len(delta)==1) and all(gloss) and not entity:
        return [g+' '+e for g,e in zip(gloss,examples)]


def contrast(ds, db, history, pair, margin):
    shapes = [components(ds,db,s) for s in pair]
    if not all(shapes):
        return
    names = ['returned fields','conditions','sources and joins','group/order/limits','set operations']
    delta = [i for i in range(5) if shapes[0][i]!=shapes[1][i]]
    if not delta:
        return
    (ca,ra),(cb,rb) = [result(ds,db,s) for s in pair]
    examples = [f'Columns {c}, {witness(a,z)}' for c,a,z in ((ca,ra,rb),(cb,rb,ra))]
    if ca==cb and Counter(ra)==Counter(rb):
        reduced = [perturbed(ds,db,s) for s in pair]
        if all(reduced) and reduced[0]!=reduced[1]:
            for j in range(2):
                examples[j] += '; reduced database '+witness(list(reduced[j][1]),list(reduced[1-j][1]))
    sides = ['; '.join(f'{names[i]}: {shapes[j][i]}' for i in delta)+'\n'+examples[j] for j in range(2)]
    return dict(history=list(history), sides=sides, execution_available=bool(ca and cb),
                nl=translation(history,pair,margin,delta,examples),
                alt_sql=pair[1], margin=margin)


def build(ds, split):
    _, base, pool, meta = sources(ds, split)
    feat = read(next(H.parent.glob(f'e498*/features_{split}_{ds}.json')))
    out = []
    for b,p,m,f in zip(base,pool,meta,feat,strict=True):
        did, tid, db = b['did'], b['tid'], b['db']
        assert all((str(x['did']),x['tid'],x.get('db',db))==(str(did),tid,db) for x in (p,m,f))
        if not tid:
            history = []
        assert tid == len(history)
        history.append(m['q'].rsplit('|',1)[-1].strip())
        row = dict(ds=ds,split=split,db=db,did=did,tid=tid,base=bool(b['after']['ts']),sql=b['sql'])
        out.append(row)
        g, bi = f['g'][:2], f['bi']
        if not tid or len(g)!=2 or bi not in (0,1):
            continue
        slot = g[1-bi]['slots'][0]
        pair = [b['sql'],p['sqls'][slot]]
        evidence = contrast(ds,db,history,pair,len(g[0]['slots'])-len(g[1]['slots']))
        if evidence:
            row.update(evidence, alt=bool(f['flags'][slot]), slot=slot)
    return out


def context(row, prior, natural):
    ds, db = row['ds'],row['db']
    columns = result(ds,db,prior)[0]
    prior_text = (simple_text(prior) or f'The previous answer returned {columns}') if natural else prior
    return ('Conversation in order:\n'+'\n'.join(row['history'])+
            f'\nPrevious submitted answer: {prior_text}\nPrevious columns: {columns}')


def prompt(row, prior, swap, natural=False):
    sides = row['nl' if natural else 'sides']
    if not natural:
        previous = components(row['ds'],row['db'],prior)
        if previous and any(previous[1]):
            inherited = {term for scope in previous[1] for term in scope}
            sides = list(sides)
            for k,sql in enumerate((row['sql'],row['alt_sql'])):
                current = components(row['ds'],row['db'],sql)
                terms = {term for scope in current[1] for term in scope}
                sides[k] += '\nPrevious filter clauses repeated verbatim: '+str(sorted(inherited & terms))
    return (context(row,prior,natural)+'\nTwo possible answers differ as follows.\nA: '+sides[int(swap)]+
            '\nB: '+sides[1-int(swap)]+'\nWhich answers the last question in context? Reply A or B.')


if __name__=='__main__':
    for split in ('train','dev'):
        for ds in ('sparc','cosql'):
            rows = build(ds,split)
            (H/f'{split}_{ds}.json').write_text(json.dumps(rows,ensure_ascii=False))
            print(split,ds,len(rows),sum('alt' in r for r in rows),flush=True)
