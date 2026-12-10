"""Ground mentioned output attributes in real schema names."""
import re
from collections import defaultdict

from e477_components import catalog

STOP={'from','what','that','have','with','give','show','list','these','those','their','which',
      'whose','does','this','about','of','the','and','for','are','was','were','can','will','please',
      'who','how','many','much','where','has','you','would','they','both','when',
      'to','a','an','s','is','on','by','in','at','it','do','as'}


def terms(text):
    text=re.sub(r'([a-z0-9])([A-Z])',r'\1 \2',text)
    words=re.findall(r'[a-z0-9]+',text.casefold())
    return {w[:-1] if len(w)>3 and w.endswith('s') and not w.endswith('ss') else w
            for w in words if w not in STOP}


def matches(ds,db,q):
    query=terms(q)
    out=defaultdict(list)
    for table,cols in catalog(ds,db).items():
        for col in cols:
            field=terms(col)
            shared=query & field
            if len(shared)>=2 and len(shared)>=len(field)-1:
                out[len(shared)].append(f'{table}.{col}')
    return [x for n in sorted(out,reverse=True) for x in sorted(out[n])][:12]
