from collections import Counter
from typed_state import HERE,update
import confirm

OUT=HERE/'dialogue_confirmation'


def normalized(s):
    return ' '.join(s.casefold().split())


def main():
    prior=HERE.parent/'e440_list_memory/confirmation'
    for ds in confirm.gen.RUNS:
        raw=confirm.gen.read(confirm.gen.ROOT/'data'/ds/'train.json')
        nonempty=[i for i,d in enumerate(raw) if d['interaction']]
        ids=confirm.gen.read(confirm.gen.EXPS/confirm.gen.MIRRORS[ds])
        skip={nonempty[i] for i in ids}
        for folder in ('e420_exclusion_transfer','e422_observed_exclusion/new_panel','e427_previous_result','e428_result_metadata','e436_display_history','e437_sort_contract'):
            skip.update(r['did'] for r in confirm.gen.read(confirm.gen.EXPS/folder/f'panel_{ds}.json'))
        for pair in confirm.gen.read(confirm.gen.EXPS/'e415_paired_scope'/f'pairs_{ds}.json'):
            skip.update(d for d,_ in pair['ends'])
        used=[]
        for folder,split in [(confirm.PRIOR,'mirror'),(confirm.PRIOR,'fresh'),(HERE.parent/'e436_display_history',None),(prior,'confirm')]:
            path=folder/(f'panel_{split}_{ds}.json' if split else f'panel_{ds}.json')
            docs=confirm.gen.read(path)
            used.extend(docs)
            if split!='mirror':
                skip.update(r['did'] for r in docs)
        if ds=='cosql':
            motivation=confirm.gen.read(confirm.PRIOR/'panel_motivation_cosql.json')
            used+=motivation
            skip.update(r['did'] for r in motivation)
        pairs={(d['db'],normalized(x),normalized(y)) for d in used for x,y in zip(d['qs'],d['qs'][1:])}
        candidates=[]
        for i,d in enumerate(raw):
            db=d['database_id']
            qs=[t['utterance'] for t in d['interaction']]
            eligible=[(db,normalized(x),normalized(y)) for x,y in zip(qs,qs[1:]) if confirm.relevant(y)]
            if i not in skip and eligible and not (set(eligible)&pairs):
                candidates.append(dict(did=i,db=db,qs=qs))
        panel=[]
        counts=Counter()
        for d in sorted(candidates,key=lambda r:confirm.gen.digest(['e441-dialogue',ds,r['did']])):
            if counts[d['db']]<4:
                counts[d['db']]+=1
                panel.append(d)
            if len(panel)==100:
                break
        OUT.mkdir(exist_ok=True)
        confirm.gen.write(OUT/f'panel_confirm_{ds}.json',panel)
    confirm.main(OUT,update,reuse=prior,replay=OUT)


if __name__=='__main__':
    main()
