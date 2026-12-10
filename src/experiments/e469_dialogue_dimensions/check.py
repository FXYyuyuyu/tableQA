"""Audit the reported pairs and examine how often the two dimensions change actual outputs."""
from collections import Counter,defaultdict
from pathlib import Path
import json
from engine import select,exp,fields,execute
H=Path(__file__).resolve().parent;E=H.parent
read=lambda p:json.loads(p.read_text())

def count_rows(tree,db):
    if not isinstance(tree,exp.Select) or tree.args.get('distinct') or any(tree.args.get(x) for x in ('group','having','limit','offset','qualify','with_')):return None
    if tree.find(exp.AggFunc) or tree.find(exp.Window):return None
    q=tree.copy();q.set('expressions',[exp.Literal.number(1)]);q.set('order',None)
    sig=execute(db,'SELECT COUNT(*) FROM ('+q.sql(dialect='sqlite')+')')
    return int(sig[1][0][0][1]) if sig else None

def main():
    res=read(H/'report.json');obs={}
    for ds in ('sparc','cosql'):
        panel=read(H/f'panel_{ds}.json');rr=read(H/f'paired_{ds}.json')
        assert len(panel)==len({r['db'] for r in rr})==len({r['did'] for r in rr})
        by=defaultdict(list);stats=Counter()
        canonical={(r['did'],r['tid']):r['base'] for r in read(E/'e448_cluster_scores'/f'calibration_{ds}.json')}
        for r in rr:
            by[r['did']].append(r);db=H.parents[2]/'data'/ds/'database'/r['db']/(r['db']+'.sqlite')
            if not r['tid']:
                assert len({a['chosen'] for a in r['arms'].values()})==1
                continue
            full=r['arms']['full'];stats['followups']+=1
            assert all(len(v['requests'])==2 for v in r['arms'].values())
            counts=[count_rows(select(fields(read(H/'requests'/(k+'.json'))['text']).get('BASE','')),db) for k in full['requests']]
            if None not in counts:stats['both_simple_countable']+=1;stats['different_source_count']+=counts[0]!=counts[1]
            slots=dict(full['candidates'])
            for k in (0,2):
                if k in slots and k+1 in slots:
                    stats['valid_output_pairs']+=1
                    stats['output_database_difference']+=execute(db,slots[k])!=execute(db,slots[k+1])
        for a in ('row','neutral','view','flat'):
            v=res[ds]['contrasts'][a]
            for m in ('em','ex','ts'):
                for name,ps in [('QM',[(t['labels']['full'][m],t['labels'][a][m]) for t in rr]),
                                ('IM',[(all(t['labels']['full'][m] for t in group),all(t['labels'][a][m] for t in group)) for group in by.values()])]:
                    assert v['paired'][name+'-'+m]==[sum(x>y for x,y in ps),sum(x<y for x,y in ps)]
        stats['archived_e422_qm_ts_correct']=sum(canonical[r['did'],r['tid']]['ts'] for r in rr)
        stats['archived_e422_im_ts_correct']=sum(all(canonical[t['did'],t['tid']]['ts'] for t in group) for group in by.values())
        obs[ds]=stats
    (H/'verification.json').write_text(json.dumps(obs,indent=2)+'\n')
if __name__=='__main__':main()
