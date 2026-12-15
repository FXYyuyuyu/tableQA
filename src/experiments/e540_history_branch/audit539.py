"""Trace where shared-history opportunity changes on previously tested dialogues."""
from collections import Counter,defaultdict
import json
from pathlib import Path

from plan540 import HERE, BASE, archive, first_edge, read

SOURCE=BASE/'e539_factorial_state'

def inspect(ds):
    old=archive(ds)
    core_ref=defaultdict(list)
    for r in read(BASE/f'e523_compact_roster/rows_full_{ds}.json'):
        core_ref[r['did']].append(r)
    old_flips={e['did']:e for e in read(HERE/f'audit_{ds}.json')['flips']}
    results=Counter()
    details=[]
    for panel in (SOURCE,SOURCE/'enriched'):
        rows=defaultdict(list)
        for r in read(panel/f'rows_complete_{ds}.json'):
            rows[r['did']].append(r)
        for did,rs in rows.items():
            orig=core_ref[did]
            native=first_edge(ds,old[did])
            e539=next((r['tid'] for r in rs if any(r['possible'])),None)
            base_first=next((r['tid'] for r in orig if not r['arms']['P167']['label']['ts']),None)
            new_first=next((r['tid'] for r in rs if not r['arms']['independent']['label']['ts']),None)
            results['dialogues']+=1
            results['e395_flip_overlap']+=did in old_flips
            results['native_first_edge']+=native is not None
            results['new_first_edge']+=e539 is not None
            results['native_edge_new_no_edge']+=native is not None and e539 is None
            results['native_edge_before_old_first_error']+=bool(native and base_first is not None and native['tid']<=base_first)
            results['new_edge_before_new_first_error']+=e539 is not None and new_first is not None and e539<=new_first
            results['native_correct_all_new_wrong_first']+=base_first is None and new_first is not None
            results['new_first_error_earlier']+=new_first is not None and (base_first is None or new_first<base_first)
            results['new_first_error_missing_old_coverage']+=new_first is not None and any(orig[new_first]['arms']['P167']['ok']) and not any(rs[new_first]['arms']['independent']['ok'])
            if native or e539 is not None or did in old_flips:
                details.append(dict(did=did,panel=panel.name,native_edge=native['tid'] if native else None,
                                     e539_edge=e539,native_first_error=base_first,new_first_error=new_first,
                                     e395_flip=old_flips.get(did,{}).get('win')))
    return dict(counts=results,details=details)

if __name__=='__main__':
    for ds in ('sparc','cosql'):
        result=inspect(ds)
        (HERE/f'bottom_audit_{ds}.json').write_text(json.dumps(result,indent=1))
        print(ds,result['counts'])
