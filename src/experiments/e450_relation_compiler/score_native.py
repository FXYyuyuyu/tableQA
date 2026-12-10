import importlib.util,os,pickle,sys
from collections import Counter
from pathlib import Path
HERE=Path(os.environ.get('RELATION_TRIAL_DIR', Path(__file__).resolve().parent)).resolve()
EXPS=HERE.parent
stage=sys.argv[1]
if stage=='select':
    os.environ['ROWSET_EXPERIMENT_OUT']=str(HERE)
    sys.path.insert(0,str(EXPS/'e438_rowset_generation'))
    from select_pool import main
    main(slot=1)
else:
    spec=importlib.util.spec_from_file_location('relation_slot_metrics',EXPS/'e447_relation_slot/score.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.HERE=HERE
    cache=pickle.loads((m.ARCH/'candidate_cache.pkl').read_bytes())
    result={}
    for ds in ('sparc','cosql'):
        result[ds]=m.slot(ds,cache)
        rows=m.read(HERE/f'paired_{ds}.json')
        result[ds]['contrasts']={a+'-'+b:m.comparison(rows,a,b) for a,b in [('compiled','native'),('compiled','text'),('text','native')]}
        ctr=Counter()
        for d in m.read(HERE/f'panel_mirror_{ds}.json'):
            for r in m.read(HERE/'dialogs'/f"mirror-{ds}-{d['did']}.json"):
                a=r['arms']['compiled'];ctr[a['reason']]+=1
                if a.get('compiled_sql'):
                    ctr['compiled_nonempty']+=bool(a['sql'])
                    ctr['retains_scope_cte']+='__scope' in a['sql'].lower()
        result[ds]['compiler']=ctr
    m.write(HERE/'report.json',result)
