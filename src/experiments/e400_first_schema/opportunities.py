"""Post-hoc attribution on e358 dialogs with exactly the first turn wrong."""
import json
import os
import sys
from collections import Counter,defaultdict
from selection import OUT,query,exp

def main():
    os.environ['EXPERIMENT_OUT']=str(OUT)
    path=OUT.parent/'e345_dev_fullstack/run.py'
    ns={'__name__':'definitions_only','__file__':str(path)}
    exec(compile(path.read_text(),str(path),'exec'),ns)
    import sel as S
    def read(path):return json.loads(path.read_text())
    result={}
    for ds in ('sparc','cosql'):
        data=read(OUT.parent/'e273_select_train'/f'cache_dev_e335ng_{ds[0]}.json')
        for r in data:r['cands']=r['cands'][:7]
        core=ns['formal_candidates'](ds,data,S)
        flags=read(OUT.parent/'e396_dev_history/history'/f'paired_{ds}.json')
        groups=defaultdict(list)
        for r,t in zip(core,flags):
            assert (r['did'],r['tid'],r['db'])==(t['did'],t['tid'],t['db'])
            groups[r['did']].append((r,t['arms']['typed_select']))
        stats=Counter();cases=[]
        for did,g in groups.items():
            r,arm=g[0];assert r['tid']==0
            if arm['final']['ts'] or not all(a['final']['ts'] for _,a in g[1:]):continue
            stats['only_first']+=1
            if arm['support']:
                stats['covered']+=1;continue
            ast=query(ds,r['db'],r['gold']);others=[query(ds,r['db'],c['sql'] or '') for c in r['cands']]
            same=False
            if ast is not None:
                stats['simple_bound_gold']+=1
                stats['gold_without_join']+=not bool(ast.args.get('joins'))
                def body(a):
                    b=a.copy();b.set('expressions',[exp.Star()]);return b
                same=any(a is not None and body(a)==body(ast) for a in others)
                stats['same_body_any']+=same
            cases.append(dict(did=did,q=r['q'],gold=r['gold'],same_body_any=same))
        result[ds]=dict(stats=stats,uncovered_cases=cases)
    (OUT/'first_opportunities.json').write_text(json.dumps(result,indent=2))
    for ds,o in result.items():print(ds,o['stats'])
if __name__=='__main__':main()
