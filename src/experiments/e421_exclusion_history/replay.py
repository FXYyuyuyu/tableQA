from collections import defaultdict
from pathlib import Path
import sys

OUT=Path(__file__).resolve().parent
EXPS=OUT.parent
sys.path.insert(0,str(EXPS/'e418_exclusion'))
from run import read, write, rows
sys.path.insert(0,str(EXPS/"e418_exclusion"))
from score import summarize

from submit import NEGATION, submit


def main():
    report={}
    for split in ('train','dev','transfer'):
        report[split]={}
        for ds in ('sparc','cosql'):
            if split=='transfer':
                paired=read(EXPS/'e420_exclusion_transfer'/f'paired_{ds}.json')
                inputs=paired
            else:
                paired=read(EXPS/'e419_filtered_exclusion'/f'paired_{split}_{ds}.json')
                inputs=list(rows(split,ds))
            groups=defaultdict(list)
            for t,r in zip(inputs,paired):
                assert (t['did'],t['tid'])==(r['did'],r['tid'])
                groups[t['did']].append((t,r))
            results={}
            for mode in ('explicit','carry'):
                events={}
                carried=0
                cases=[]
                for g in groups.values():
                    prev=None
                    for t,r in g:
                        sql,signature=submit(t['q'],t['sql'],prev if mode=='carry' else None)
                        keep=signature is not None
                        if keep:
                            assert r['changed'] and sql==r.get('submitted',r['sql'])
                            events[t['did'],t['tid']]={'scores':{mode:r['after']}}
                            carried+=not bool(NEGATION.search(t['q']))
                        prev=signature
                        cases.append(dict(did=t['did'],tid=t['tid'],db=t['db'],changed=keep,
                                          before=t['labels'],after=r['after'] if keep else t['labels'],sql=sql))
                values=summarize({k:[t for t,_ in g] for k,g in groups.items()},events,mode)
                results[mode]=dict(changed=len(events),carried=carried,**values)
                write(OUT/f'paired_{split}_{ds}_{mode}.json',cases)
            report[split][ds]=results
            print(split,ds,[(m,r['changed'],r['carried'],r['counts']) for m,r in results.items()],flush=True)
    write(OUT/'report.json',report)


if __name__=='__main__':main()
