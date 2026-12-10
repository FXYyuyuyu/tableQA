"""Audit a two-donor gate using only information available before the third call."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope

from policy526 import observations, request_text

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'e476_evolutionary_chains'))
from policy import execute

RANK = re.compile(r'\b(count|how many|each|per|average|most|least|first|last|highest|lowest|order|sort)\b', re.I)
BIND = re.compile(r'\b(named|called|whose|where|located|belong)\b', re.I)


def receiver(question):
    if RANK.search(question):
        return 1
    if BIND.search(question):
        return 0
    return 2


def fields(ds, db, sql):
    """Keep direct physical field declarations local to their SELECT scope."""
    try:
        tree = sqlglot.parse_one(sql, read='sqlite')
        schema = observations.columns(ds, db)
        result = set()
        for scope in traverse_scope(tree):
            select = scope.expression
            if not isinstance(select, exp.Select):
                continue
            sources = {name.lower(): src for name, src in scope.sources.items()}
            for col in scope.columns:
                if col.find_ancestor(exp.Select) is not select:
                    continue
                rel = sources.get(col.table.lower()) if col.table else None
                if not col.table:
                    # A derived or ambiguous source can shadow a physical column.
                    if not all(isinstance(v, exp.Table) for v in sources.values()):
                        continue
                    owners = [v for v in sources.values() if col.name.lower() in schema.get(v.name.lower(), ())]
                    rel = owners[0] if len(owners) == 1 else None
                if not isinstance(rel, exp.Table) or col.name.lower() not in schema.get(rel.name.lower(), ()):
                    continue
                parent = col
                while parent.parent is not select:
                    parent = parent.parent
                role = 'project' if parent in select.expressions else parent.key
                if role in ('project', 'where', 'group', 'order', 'having'):
                    result.add((rel.name.lower(), col.name.lower(), role))
        return result
    except (sqlglot.errors.SqlglotError, ValueError):
        return set()


def main(ds):
    meta = json.loads((HERE.parent / 'e383_baseline_interface' / f'pool_{ds}_scoped_values.json').read_text())
    directory = HERE / 'rollouts' / ds
    rows = {(r['did'],r['tid']):r for r in meta}
    stats = Counter()
    hits = []
    for p in sorted(directory.glob('*.json')):
        rollout = json.loads(p.read_text())
        for tid in range(1,len(rollout)):
            row = rows[p.stem,tid]
            idx = receiver(request_text(row['q']))
            donors = [k for k in range(3) if k != idx]
            now = rollout[tid]['own']
            prev = rollout[tid-1]['own']
            db = row['db']
            answers = [execute(ds,db,now[k]['sql']) for k in donors]
            stats['followups'] += 1
            if any(a[0] not in ('ok','empty') for a in answers) or answers[0][1] == answers[1][1]:
                continue
            stats['visible_split'] += 1
            diff = fields(ds,db,now[donors[0]]['sql']) ^ fields(ds,db,now[donors[1]]['sql'])
            if not diff:
                continue
            stats['with_field_role_difference'] += 1
            sources = []
            for k in [idx,*donors]:
                s = prev[k]['sql']
                sources.append(fields(ds,db,s) if execute(ds,db,s)[0] in ('ok','empty') else set())
            extra = diff & ((sources[1] | sources[2]) - sources[0])
            if extra:
                hits.append(dict(did=p.stem,tid=tid,receiver=now[idx]['slot'],fields=sorted(extra)))
    stats['novel_prior_peer_field_role'] = len(hits)
    (HERE/f'disagreement_{ds}.json').write_text(json.dumps(dict(stats=stats,hits=hits),indent=2))
    print(ds,stats)


if __name__ == '__main__':
    main(sys.argv[1])
