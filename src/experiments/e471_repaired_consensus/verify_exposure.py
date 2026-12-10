"""Check first divergences using the archive's original, expanded execution budget."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
import pickle
import sys
from census import H, E, ROOT, read, write
sys.path.insert(0, str(E/'e392_history_factorial'))
from generate_full import signature

@lru_cache(256)
def exact_group(db_path, sqls):
    groups = defaultdict(list)
    for slot,sql in enumerate(sqls):
        value = signature(sql, db_path)
        if value is not None:
            groups[value].append(slot)
    return max(groups.values(),key=lambda slots:(len(slots),-slots[0]),default=[])


def targets(group, donor_sqls, private_sqls):
    return [donor_sqls[group[0]] if len(group)>=4 and k not in group else s
            for k,s in enumerate(private_sqls)]


def main():
    packets = pickle.loads((E/'e392_history_factorial/candidate_cache.pkl').read_bytes())
    repair = {(ds,db,s):v['value']['sql'] for (ds,s,_,db),v in packets.items() if not v['error']}
    result = {}
    for ds in ('sparc','cosql'):
        bounded = read(H/f'exposure_{ds}.json')
        exceptions = set(map(tuple,bounded['mismatches']))
        verified,counts = {},Counter()
        for d in map(json.loads,(E/'e392_history_factorial'/f'dialogs_{ds}.jsonl').open()):
            did, db = d['did'],d['db']
            path = ROOT/'data'/ds/'database'/db/(db+'.sqlite')
            for j,turn in enumerate(d['turns'][:-1]):
                counts['transitions']+=1
                tr=turn['arms']['gated_sql_prev']
                raw=tuple(t['pred_sql'] for t in tr['chains'])
                fixed=tuple(repair[ds,db,s] for s in raw)
                if raw==fixed and (did,j) not in exceptions:
                    continue
                before,after=exact_group(path,raw),exact_group(path,fixed)
                receiving=[k for k in range(7) if len(before)>=4 and k not in before]
                actual=[k for k,t in enumerate(d['turns'][j+1]['arms']['gated_sql_prev']['chains']) if t['history_intervened']]
                assert (len(before), before[0] if before else None, receiving)==(tr['votes'],tr['winner'],actual)
                old,new=targets(before,raw,raw),targets(after,fixed,raw)
                slots=[k for k in range(7) if old[k]!=new[k]]
                counts['different_transitions']+=bool(slots)
                if slots and did not in verified:
                    verified[did]=(j,slots,[old[k] for k in slots],[new[k] for k in slots])
        expected={c['did']:(c['j'],c['slots'],c['before'],c['after']) for c in bounded['cases']}
        assert expected==verified
        counts['different_dialogues']=len(verified)
        result[ds]=dict(counts=counts,confirmed_first_exposures=True,bounded_exceptions=bounded['mismatches'])
    write(H/'exact_exposure.json',result)

if __name__=='__main__':
    main()
