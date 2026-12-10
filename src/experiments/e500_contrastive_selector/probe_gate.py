from build_pairs import H,read,signature,perturbed
import json
flags=[]
for sp in ('train','dev'):
    for ds in ('sparc','cosql'):
        for r in read(H/f'{sp}_{ds}.json'):
            options=r['choices'];db=r['db'];rr=[]
            if options:
                incumbent=options[0]['sql']
                orig=signature(ds,db,incumbent);dry=perturbed(ds,db,incumbent)
                for c in options[1:]:
                    new=signature(ds,db,c['sql']);changed=perturbed(ds,db,c['sql'])
                    rr.append(dict(same=orig is not None and new is not None and orig==new,split=dry is not None and changed is not None and dry!=changed))
            flags.append(rr)
(H/'probe_flags.json').write_text(json.dumps(flags))
