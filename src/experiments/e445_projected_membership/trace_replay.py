"""Check whether a local value-membership option can reverse the observed e442 voting error."""
from run_membership import HERE,EXPS,gen,vocabulary,matches,proposal,decide

def main():
    for ds in gen.RUNS:
        metas=gen.read(gen.ROOT/'data'/ds/'tables.json')
        vocabs={m['db_id']:vocabulary(m) for m in metas}
        source=EXPS/'e442_evidence_delta'
        panel=gen.read(source/f'panel_mirror_{ds}.json')
        gen.write(HERE/f'panel_mirror_{ds}.json',panel)
        changes=[]
        for d in panel:
            db=d['db']
            path=gen.ROOT/'data'/ds/'database'/db/(db+'.sqlite')
            trace=gen.read(source/'dialogs'/f"mirror-{ds}-{d['did']}.json")
            out=[]
            for j,r in enumerate(trace):
                p=r['arms']['shared']
                alt=proposal(p['prev'],p['sql'],matches(r['q'],vocabs[db]),vocabs[db],path)
                chosen=p['sql']
                if alt:
                    gate=decide(p['prev'],p['sql'],alt,d['qs'][:j+1],8017+int(d['did'])%2)
                    changes.append(dict(did=d['did'],tid=j,db=db,**alt,**gate))
                    if gate['accepted']:
                        chosen=alt['proposal']
                out.append(dict(did=d['did'],tid=j,db=db,q=r['q'],arms={'shared':{'sql':p['sql']},'option':{'sql':chosen}}))
            gen.write(HERE/'dialogs'/f"mirror-{ds}-{d['did']}.json",out)
        gen.write(HERE/f'trace_options_{ds}.json',changes)
        print(ds,len(changes),flush=True)

if __name__=='__main__':
    main()
