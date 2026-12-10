"""Prune only recurring duplicate votes in a contest with competing lineages."""
from collections import defaultdict
from functools import lru_cache

from sqlglot import exp,parse
from sqlglot.errors import SqlglotError


@lru_cache(maxsize=4096)
def shape(sql):
    if not sql:
        return None
    try:
        nodes=parse(sql,read='sqlite')
        if len(nodes)==1 and isinstance(nodes[0],exp.Query):
            return nodes[0].sql(dialect='sqlite',normalize=True)
    except (SqlglotError,ValueError):
        return None
    return None


def prune(row,chosen,system,prior,same_ancestry):
    if not prior:
        return chosen
    db=row['db']
    groups=defaultdict(list)
    for c in row['cands']:
        x=system.exq(c['sql'],db)
        if x is not None:
            groups[x['sig']].append(c)
    ranked=sorted(groups.values(),key=lambda g:(-len(g),g[0]['slot']))
    if len(ranked)<2 or len(ranked[1])<2:
        return chosen
    first,runner=ranked[:2]
    if len(first)>len(runner)+2 or len(first)<3 or chosen['sql'] not in {c['sql'] for c in first}:
        return chosen
    def distinct(group):
        keep={}
        for c in group:
            i=c['slot']
            current=shape(c['sql'])
            previous=shape(prior[i])
            if not current or (same_ancestry and not previous):
                lineage=('slot',i)
            else:
                lineage=(current,previous) if same_ancestry else (current,)
            # Retain the already preferred SQL if multiple slots cast the same syntactic vote.
            if lineage not in keep or c['slot']==chosen['slot']:
                keep[lineage]=c
        return list(keep.values())
    surviving=distinct(first)
    if len(surviving)==len(first) or len(distinct(runner))<=len(surviving):
        return chosen
    removed={c['slot'] for c in first}-{c['slot'] for c in surviving}
    kept=[c for c in row['cands'] if c['slot'] not in removed]
    return system.select(dict(row,cands=kept),prune=False,use_route=False)
