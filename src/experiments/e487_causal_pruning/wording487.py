"""Check whether a slot returns the fields or scalar operation explicitly requested."""
import re
from functools import lru_cache

import sqlglot
from sqlglot import exp

from common479 import last_request

# Restrict field directions to short enumerations in the request's output position.
OUTPUT = re.compile(r"^(?:(?:also|please|now)\s+)*(?:list|show(?: me)?|give(?: me)?|tell me|return|display|what (?:are|is)|which are)\s+(.+)", re.I)
BOUNDARY = re.compile(r"\s+(?:of|for|from|among|where|who|whose|which|that|with|in|on|ordered|sorted)\b",re.I)
SCALAR = (('COUNT',r'^(?:how many\b|(?:what is |give me |show me )?(?:the )?(?:total )?number of\b)'),
          ('AVG',r'^(?:what is |give me |show me |calculate |find )(?:the )?average\b'),
          ('SUM',r'^(?:what is |give me |show me |calculate |find )(?:the )?sum of\b'))


def tokens(value):
    value=re.sub(r'([a-z])([A-Z])',r'\1 \2',value).lower()
    return tuple(w[:-1] if len(w)>2 and w.endswith('s') and not w.endswith(('ss','us')) else w
                 for w in re.findall(r'[a-z0-9]+',value))


@lru_cache(maxsize=2048)
def request(question):
    q=last_request(question).casefold().strip().rstrip('.?!')
    q=re.sub(r'^(?:(?:now|please|also)\s+)+','',q)
    for op,pattern in SCALAR:
        if re.search(pattern,q):
            return ('op',op)
    m=OUTPUT.match(q)
    if not m:
        return None
    segment=BOUNDARY.split(m[1],maxsplit=1)[0]
    clean=re.sub(r'\b(?:all|their|the|those|these|its|his|her|each|corresponding)\b',' ',segment)
    cols=tuple(tokens(x) for x in re.split(r'\s+and\s+|,',clean) if x.strip())
    if not cols or any(not x or len(x)>4 for x in cols):
        return None
    return ('cols',cols)


def evidence(spec,sql):
    try:
        tree=sqlglot.parse_one(sql,read='sqlite')
    except (ValueError,sqlglot.errors.SqlglotError):
        return None
    if not isinstance(tree,exp.Select):
        return None
    projs=[x.unalias() for x in tree.expressions]
    if spec[0]=='op':
        if any(isinstance(p,exp.AggFunc) and p.key.upper()==spec[1] for p in projs):
            return True
        # A stored count or several alternative SQL idioms may return a scalar.
        if all(isinstance(p,exp.Column) for p in projs) and not any(
                set(tokens(p.name)) & {'count','number','num','total','avg','average','sum'} for p in projs):
            return False
        return None
    if not all(isinstance(p,exp.Column) and not p.is_star for p in projs):
        return None
    cols=[tokens(p.name) for p in projs]
    return sorted(cols)==sorted(spec[1])


def retract(q,sqls,src,receiver,opposition):
    spec=request(q)
    if not spec or any(evidence(spec,sqls[j]) is not True for j in (src,receiver)):
        return []
    if any(evidence(spec,sqls[j]) is not False for j in opposition):
        return []
    return list(opposition)


def head_projection(question):
    parts=[s.strip().lower().strip(' .?!') for s in question.split('|') if s.strip()]
    if not parts:
        return None
    q=parts[-1]
    if q in {'yes','yes please','correct','yes that is correct'} and len(parts)>=2:
        m=re.search(r'\b(?:do you mean|are you (?:asking for|referring to))\s+(?:the\s+)?(.+)$',' '.join(parts[-2].split()))
        if m:
            col=tokens(m[1])
            if 1<=len(col)<=4 and col[-1] in ('id','name','date','code'):
                return ('confirmed',col)
    if (re.search(r'\b(?:most|least|highest|lowest|greatest|fewest|largest|smallest)\b',q)
            and re.search(r'\b(?:which|who|most common|least common)\b',q)
            and not re.search(r'[,;]|\b(?:and|also|both|number of|how many)\b',q)):
        return ('entity',)
    return None


def membership(spec,sql):
    try:
        q=sqlglot.parse_one(sql,read='sqlite')
    except (ValueError,sqlglot.errors.SqlglotError):
        return None
    if not isinstance(q,exp.Select) or not q.expressions:
        return None
    xs=[x.unalias() for x in q.expressions]
    if any(x.is_star for x in xs):
        return False
    if any(isinstance(x,exp.AggFunc) for x in xs):
        return False
    if not all(isinstance(x,exp.Column) for x in xs):
        return None
    if spec[0]=='entity':
        return True if len(xs)==1 else None
    return len(xs)==1 and tokens(xs[0].name)==spec[1]


def symmetric(question,sqls,receiver):
    spec=head_projection(question)
    if spec is None:
        return []
    flags=[membership(spec,s) if s else None for s in sqls]
    if sum(x is True for j,x in enumerate(flags) if j!=receiver)<2:
        return []
    return [j for j,x in enumerate(flags) if x is False]
