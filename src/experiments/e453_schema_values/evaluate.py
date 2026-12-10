import sys,os,pickle,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
EXPS=HERE.parent
if sys.argv[1]=='select':
    os.environ['ROWSET_EXPERIMENT_OUT']=str(HERE)
    sys.path.insert(0,str(EXPS/'e438_rowset_generation'))
    from select_pool import main
    main(slot=1)
else:
    spec=importlib.util.spec_from_file_location('slot_scores',EXPS/'e447_relation_slot/score.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.HERE=HERE
    cache=pickle.loads((m.ARCH/'candidate_cache.pkl').read_bytes())
    results={}
    for ds in ('sparc','cosql'):
        results[ds]=m.slot(ds,cache)
        first=m.read(EXPS/'e447_relation_slot'/f'paired_{ds}.json')
        second=m.read(HERE/f'paired_{ds}.json')
        for old,new in zip(first,second):
            assert (old['did'],old['tid'],old['gold'])==(new['did'],new['tid'],new['gold']) and old['labels']['archive']==new['labels']['archive']
            for view in ('ddl','compact'):
                a='relation_'+view
                new['labels'][a]=old['labels'][a];new['slot_labels'][a]=old['slot_labels'][a]
        for view in ('ddl','compact'):
            a='relation_'+view
            results[ds][a+'_values_vs_no_values']=dict(system=m.comparison(second,a+'_values',a),slot=m.comparison([dict(r,labels=r['slot_labels']) for r in second],a+'_values',a))
    m.write(HERE/'report.json',results)
